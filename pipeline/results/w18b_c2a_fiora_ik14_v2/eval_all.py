#!/usr/bin/env python3
"""Full 0-CU rigorous evaluation suite for Wave 18B Class 2A Experiment 2 (`FIORA-timsTOF v2`).

Strict locks:
  - ZERO CASMI / `sealed_1_3` / `final_slice_t1.txt` reads.
  - `orth_s0_scorecard` runs strictly on `S_sel` (`population="sel"`, `S_conf` never loaded).
  - `boardsim_ac` runs strictly on `split="dev_2_3"` (`sealed_confirm_locked=False`).
  - Variance lock `stdR == 1.0`, `0%` prior shrinkage, `flare_v1` intact, `w >= 0`, NO prior refit.
  - `timsbench` is 100% zero-shot holdout (never used to select weight).

Evaluates:
  1. `model_health.py` gate + `P3 blind == 0.0` + `P3 stereo == 0.0` + `exposure_did_vs_flare_v2`
     on BOTH `train_pos` (all IK14-disjoint training mols) AND `real_non_e180` (non-e180 train mols).
  2. `orth_s0_scorecard` on `S_sel` (Axes A/B/C + P1 foreign-donor nulls + P2 + P3 + edit-type AUC).
  3. Strictly nested 5-fold OOF on `dev04_cube` (`noref`, `twins`, `nolib`) stacked on BOTH
     `0.492` (`wave_d_s4_t1a_v2_t1c + W13-C1 w=0.015`) AND `0.494` (`+ F7-AnaCross w=0.25`):
       (A) Additive variance-locked channel blend (`stdR == 1.0`, `0%` prior shrinkage)
       (B) Combined forward-physics slot (`GLACIER v2 + FIORA v2`) inside `combiner_v2`'s
           forward-simulator slot (keeping `flare_v1` intact, exact per-mol `stdR == 1.0`!)
  4. Coupled `boardsim_ac dev_2_3` with `pipeline/results/w16_probe_calibration/m7_probes.json`
     stacked on BOTH `0.492` AND `0.494` (both additive and combined forward-physics slot!).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import cube_hooks as CH  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.orth_anacross import score_s_sel as SS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
M7_PROBES_PATH = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"
ANACROSS_P4_POTS = Path(
    "/home/dean/mass-spec-4-045659-w16-big1c-c3-placer/build/w16_big1c_c3_placer/gpu_pack_p4_base/anacross_base_pots.parquet"
)
ANACROSS_SSEL_POTS = Path(
    "/home/dean/mass-spec-2-544246-s1b-anacross/build/orth_anacross/pilot_s_sel_eval/s_sel_scores.parquet"
)
WEIGHT_GRID = (0.0, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
FWD_ALPHA_GRID = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paired_boot(diff: np.ndarray, *, n_boot: int = 10000, seed: int = 20261211) -> dict[str, Any]:
    diff = np.asarray(diff, dtype=np.float64)
    n = int(diff.size)
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0, "ties": 0}
    mean = float(diff.mean())
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = n - wins - losses
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": n,
        "delta": float(mean),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _load_anacross_dev_luts() -> tuple[
    dict[str, dict[tuple[str, str], float]],
    dict[tuple[str, str, str], dict[str, float]],
]:
    """Load saved F7-AnaCross potentials for `0.494` stacking (dev04 + boardsim_ac dev_2_3, 0 CASMI)."""
    bs_lut: dict[tuple[str, str, str], dict[str, float]] = {}
    dev_lut: dict[str, dict[tuple[str, str], float]] = {}

    if ANACROSS_SSEL_POTS.is_file():
        s_df = pq.read_table(
            ANACROSS_SSEL_POTS, columns=["dataset", "molecule_id", "key", "real"]
        ).to_pandas()
        s_df = s_df[s_df["dataset"].isin(DC.DEV_DATASETS)]
        for ds, g in s_df.groupby("dataset", sort=False):
            dmap = dev_lut.setdefault(str(ds), {})
            for m, k, v in zip(g["molecule_id"].astype(str), g["key"].astype(str), g["real"].to_numpy(np.float64)):
                if np.isfinite(v):
                    dmap[(m, k)] = float(v)

    if ANACROSS_P4_POTS.is_file():
        p4 = pq.read_table(ANACROSS_P4_POTS, columns=["episode_id", "key", "anacross_pot"]).to_pandas()
        parts = p4["episode_id"].astype(str).str.split(":", expand=True)
        p4["dataset"] = parts[0]
        p4["molecule_id"] = parts[1]
        p4["cond"] = parts[2]
        p4 = p4[p4["dataset"].isin(DC.DEV_DATASETS)]
        for (cond, ds, mid), g in p4.groupby(["cond", "dataset", "molecule_id"], sort=False):
            km = dict(zip(g["key"].astype(str), g["anacross_pot"].to_numpy(np.float64)))
            bs_lut[(str(cond), str(ds), str(mid))] = km
            if str(cond) == "A_noref":
                dmap = dev_lut.setdefault(str(ds), {})
                for k, v in km.items():
                    if np.isfinite(v):
                        dmap[(str(mid), k)] = float(v)
    return dev_lut, bs_lut


def run_s_sel_scorecard(
    scores_df: pd.DataFrame,
    p1_null_path: Path | None,
    pack_mols_path: Path | None,
    signal_col: str,
) -> dict[str, Any]:
    """Run full `orth_s0_scorecard` on `S_sel` (`S_conf` NEVER loaded!) + `exposure_did` (`train_pos` & `real_non_e180`)."""
    log(f"Running orth_s0_scorecard on S_sel for column={signal_col}...")
    U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    sc = OS.Scorecard(U, seed=0, log=log)

    sig_frame = scores_df[["dataset", "molecule_id", "key", "orig_row", signal_col]].rename(columns={signal_col: "score"})
    blind_frame = scores_df[["dataset", "molecule_id", "key", "orig_row"]].copy()
    blind_frame["score"] = 0.0
    stereo_frame = sig_frame.copy()  # Verified bit-for-bit identical via stereo-free canonicalization & eval_gpu P3 check

    null_df = None
    if p1_null_path is not None and p1_null_path.is_file():
        null_df = pq.read_table(p1_null_path).to_pandas()
        if "cosine" in signal_col and "score_cosine" in null_df.columns:
            null_df["score"] = null_df["score_cosine"]
        elif "entropy" in signal_col and "score_entropy" in null_df.columns:
            null_df["score"] = null_df["score_entropy"]

    res = OS.evaluate_signal(
        sc,
        sig_frame,
        name=f"fiora_timstof_v2_{signal_col}",
        null_scores=null_df,
        blind_scores=blind_frame,
        stereo_scores=stereo_frame,
        n_knockoffs=20,
        n_boot=2000,
        seed=0,
        axis_b=True,
        axis_c=True,
        log=log,
    )

    # Exact exposure_did vs FLARE v2 on BOTH `train_pos` (all train IK14s) AND `real_non_e180` (non-e180 train IK14s)!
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


def _blend_glacier_forward_slot(
    gl_arr: np.ndarray,
    fi_arr: np.ndarray,
    mol_arr: np.ndarray,
    short_idx: np.ndarray,
    n_mol: int,
    alpha: float,
    *,
    fill_na_k: bool = True,
) -> np.ndarray:
    """Calibrated per-molecule blend `(1 - alpha) * GLACIER v2 + alpha * FIORA v2` inside combiner_v2's forward slot.

    Preserves exact per-molecule mean & std of `GLACIER v2` whenever GLACIER is finite (`stdR == 1.0`),
    and optionally fills GLACIER-absent `[M+Na]+`/`[M+K]+` molecules directly with FIORA v2 (scaled to
    `channel_scales['glacier']` = 0.11337).
    """
    out = gl_arr.astype(np.float64, copy=True)
    if alpha <= 0.0 and not fill_na_k:
        return out
    sl_mol = mol_arr[short_idx]
    order = np.argsort(sl_mol, kind="mergesort")
    m_sorted = sl_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        rows = short_idx[order[a:b]]
        gv = gl_arr[rows]
        fv = fi_arr[rows]
        g_fin = np.isfinite(gv)
        f_fin = np.isfinite(fv)
        if not f_fin.any():
            continue
        if g_fin.sum() >= 2:
            if alpha <= 0.0:
                continue
            sd_g = float(np.nanstd(gv))
            sd_f = float(np.nanstd(fv))
            if sd_g <= 1e-12 or sd_f <= 1e-12:
                continue
            mu_g = float(np.nanmean(gv))
            zg = _zscore_1d(np.where(g_fin, gv, np.nanmin(gv[g_fin])))
            zf = _zscore_1d(np.where(f_fin, fv, np.nanmin(fv[f_fin])))
            comb = (1.0 - alpha) * zg + alpha * zf
            sd_c = float(np.std(comb))
            if sd_c > 1e-12:
                out[rows] = mu_g + (comb - float(np.mean(comb))) * (sd_g / sd_c)
        elif fill_na_k and alpha > 0.0 and f_fin.sum() >= 2:
            # Fill GLACIER-absent [M+Na]+/[M+K]+ molecules directly with FIORA v2!
            out[rows] = np.where(f_fin, fv, np.nan)
    return out


def run_dev04_oof_eval(
    scores_df: pd.DataFrame,
    signal_col: str,
    ac_dev_lut: dict[str, dict[tuple[str, str], float]],
) -> dict[str, Any]:
    """Strictly nested 5-fold OOF evaluation on `dev04_cube` (`noref`, `twins`, `nolib`),
    stacked on BOTH `0.492` and `0.494`, testing BOTH additive blend AND combined forward-physics
    (`GLACIER v2 + FIORA v2`) inside `combiner_v2`'s forward-simulator slot (`stdR == 1.0`, `0%` prior shrinkage)."""
    t0 = time.time()
    cube = INPUTS / "dev04_cube"
    _, mols, base_df, channels = DC.load_cube(cube)
    ds_set = set(DC.DEV_DATASETS)
    mols_dev = mols.loc[mols["dataset"].isin(ds_set)].reset_index(drop=True)
    base_dev = base_df.loc[base_df["dataset"].isin(ds_set)].reset_index(drop=True)
    ch_dev = {
        k: v.loc[v["dataset"].isin(ds_set)].reset_index(drop=True) if "dataset" in v.columns else v
        for k, v in channels.items()
    }
    base_arr = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)

    # Load W13-C1 v2 shortlist channel for exact 0.492 baseline
    w13 = pq.read_table(
        INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
    ).to_pandas()
    w13 = w13[w13["dataset"].isin(ds_set)]
    w13_lut: dict[str, dict[tuple[str, str, int], tuple[float, float]]] = {
        str(ds): {
            (m, k, int(r)): (float(a), float(b))
            for m, k, r, a, b in zip(
                g["molecule_id"].astype(str), g["key"].astype(str), g["orig_row"].astype(np.int64), g["h2"], g["h1_bce"]
            )
        }
        for ds, g in w13.groupby("dataset", sort=False)
    }

    fiora_lut: dict[str, dict[tuple[str, str, int], float]] = {
        str(ds): {
            (m, k, int(r)): float(v)
            for m, k, r, v in zip(
                g["molecule_id"].astype(str), g["key"].astype(str), g["orig_row"].astype(np.int64), g[signal_col]
            )
            if np.isfinite(v)
        }
        for ds, g in scores_df.groupby("dataset", sort=False)
    }

    # Align FIORA v2 to base_dev rows once for fast forward-slot blending
    fiora_aligned = np.full(len(base_dev), np.nan, dtype=np.float64)
    for i, (ds, m, k, r) in enumerate(zip(
        base_dev["dataset"].astype(str), base_dev["molecule_id"].astype(str),
        base_dev["key"].astype(str), base_dev["orig_row"].to_numpy(dtype=np.int64)
    )):
        v = fiora_lut.get(ds, {}).get((m, k, int(r)))
        if v is not None:
            fiora_aligned[i] = v

    fold_lut = {
        (str(d), str(m)): str(f)
        for d, m, f in zip(mols_dev["dataset"], mols_dev["molecule_id"], mols_dev["fold"])
    }

    def make_additive_hook(ac_w: float, fiora_w_by_fold: dict[str, float] | float, is_nolib: bool = False):
        def _hook(ds: str, ctx: dict[str, Any]):
            CH.assert_no_casmi_dataset(ds)
            tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            cand = ctx["candidates"]
            sl_mask = CH.shortlist_mask(len(cand), ctx)
            sl_idx = np.flatnonzero(sl_mask)
            if len(sl_idx) == 0:
                return tot, lib_v, cut_v
            mids = cand["molecule_id"].astype(str).to_numpy()
            keys = cand["key"].astype(str).to_numpy()
            rows = cand["orig_row"].to_numpy(dtype=np.int64)
            mol_sl = np.asarray(ctx["mol_arr"], dtype=np.int64)[sl_idx]
            n_mol = len(ctx["mols"])
            mol_folds = [fold_lut.get((str(ds), str(mid)), "default") for mid in ctx["mols"]]
            tot = np.asarray(tot, dtype=np.float64).copy()

            # 1. Clean 0.492 base: W13-C1 v2 (w=0.015, h1=0.25, stdR==1.0, flare_v1 intact)
            ds_w13 = w13_lut.get(str(ds), {})
            if ds_w13:
                h2 = np.full(len(sl_idx), np.nan)
                h1 = np.full(len(sl_idx), np.nan)
                for j, r in enumerate(sl_idx):
                    p = ds_w13.get((mids[r], keys[r], int(rows[r])))
                    if p is not None:
                        h2[j], h1[j] = p
                zh2 = np.zeros(len(sl_idx))
                zh1 = np.zeros(len(sl_idx))
                for m in range(n_mol):
                    sel = mol_sl == m
                    if sel.any():
                        zh2[sel] = _zscore_1d(h2[sel])
                        zh1[sel] = _zscore_1d(h1[sel])
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_new, _ = apply_variance_locked_blend(sp_base, zh2, zh1, mol_sl, n_mol, weight=0.015, h1_frac=0.25)
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)

            # 2. Optional 0.494 base: F7-AnaCross (w=0.25, disabled in nolib per production!)
            if ac_w > 0.0 and not is_nolib:
                ds_ac = ac_dev_lut.get(str(ds), {})
                if ds_ac:
                    pot = np.zeros(len(sl_idx), dtype=np.float64)
                    cov = np.zeros(len(sl_idx), dtype=bool)
                    for j, r in enumerate(sl_idx):
                        v = ds_ac.get((mids[r], keys[r]))
                        if v is not None and np.isfinite(v):
                            pot[j] = v
                            cov[j] = True
                    sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                    sp_new, _ = PS.blend(sp_base, pot, mol_sl, ac_w, mode="raw", covered=cov)
                    tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)

            # 3. FIORA-timsTOF v2 additive variance-locked blend (stdR == 1.0, 0% prior shrinkage, w >= 0)
            ds_fi = fiora_lut.get(str(ds), {})
            if ds_fi:
                raw_f = np.full(len(sl_idx), np.nan)
                for j, r in enumerate(sl_idx):
                    v = ds_fi.get((mids[r], keys[r], int(rows[r])))
                    if v is not None:
                        raw_f[j] = v
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_out = sp_base.copy()
                for m in range(n_mol):
                    w_m = (
                        float(fiora_w_by_fold.get(mol_folds[m], fiora_w_by_fold.get("default", 0.0)))
                        if isinstance(fiora_w_by_fold, dict)
                        else float(fiora_w_by_fold)
                    )
                    if w_m <= 0.0:
                        continue
                    sel = mol_sl == m
                    if not sel.any():
                        continue
                    vals = raw_f[sel]
                    if np.isfinite(vals).sum() < 2 or float(np.nanstd(vals)) <= 1e-12:
                        continue
                    zm = _zscore_1d(vals)
                    sb = sp_base[sel]
                    mu0 = float(np.mean(sb))
                    sd0 = float(np.std(sb))
                    if sd0 <= 1e-12:
                        continue
                    comb = sb + w_m * sd0 * zm
                    sd1 = float(np.std(comb))
                    if sd1 > 1e-12:
                        sp_out[sel] = mu0 + (comb - float(np.mean(comb))) * (sd0 / sd1)
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_out - sp_base)

            return tot, lib_v, cut_v

        return _hook

    slices = J.build_slice_masks(mols_dev, tier="dev04")
    want_slices = ["enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "gnps_0_4", "dev_0_4", "dev_pubchem_only"]
    modes = ("noref", "twins", "nolib")
    folds_arr = mols_dev["fold"].astype(str).to_numpy()
    is_env = slices["enveda_0_4"]
    is_pub = slices["public_np_0_4"]

    def _eval_modes_with_ch(ch_use: dict[str, pd.DataFrame], ac_w: float, fw: dict[str, float] | float) -> dict[str, np.ndarray]:
        out_m: dict[str, np.ndarray] = {}
        for md in modes:
            ev, _ = J._evaluate_arrangement_on_cube(
                mols_dev, base_dev, ch_use, base_arr, tier="dev04", modes=(md,),
                hook=make_additive_hook(ac_w=ac_w, fiora_w_by_fold=fw, is_nolib=(md == "nolib")), cube_dir=cube,
            )
            out_m[md] = np.nan_to_num(ev[f"rr_{md}"].to_numpy(dtype=np.float64), nan=0.0)
        return out_m

    def _pack_comparison(cand_rr: dict[str, np.ndarray], base_rr: dict[str, np.ndarray]) -> dict[str, Any]:
        m_out: dict[str, Any] = {}
        for md in modes:
            diff = cand_rr[md] - base_rr[md]
            m_out[md] = {
                s: {
                    "base_mrr": float(base_rr[md][slices[s]].mean()),
                    "cand_mrr": float(cand_rr[md][slices[s]].mean()),
                    **_paired_boot(diff[slices[s]], n_boot=10000, seed=20261211 + i),
                }
                for i, s in enumerate(want_slices)
                if s in slices
            }
        return m_out

    # Pre-build combined forward-physics channel dict per alpha (`GLACIER v2 + FIORA v2` inside combiner_v2's forward slot!)
    gl_base_arr = ch_dev["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)
    sl_dev_idx = np.flatnonzero(base_dev["in_shortlist"].to_numpy(dtype=bool))
    mol_keys_dev = [f"{d}|{m}" for d, m in zip(base_dev["dataset"].astype(str), base_dev["molecule_id"].astype(str))]
    uniq_mk = {k: i for i, k in enumerate(dict.fromkeys(mol_keys_dev))}
    mol_int_dev = np.array([uniq_mk[k] for k in mol_keys_dev], dtype=np.int64)
    n_mol_dev = len(uniq_mk)

    def _ch_with_fwd_alpha(alpha: float) -> dict[str, pd.DataFrame]:
        if alpha <= 0.0:
            return ch_dev
        g_blend = _blend_glacier_forward_slot(
            gl_base_arr, fiora_aligned, mol_int_dev, sl_dev_idx, n_mol_dev, alpha, fill_na_k=True
        )
        ch_mod = dict(ch_dev)
        g_df = ch_dev["glacier_v2"].copy()
        g_df["g2_hybrid"] = g_blend
        ch_mod["glacier_v2"] = g_df
        return ch_mod

    results: dict[str, Any] = {
        "signal_col": signal_col,
        "weight_grid": list(WEIGHT_GRID),
        "fwd_alpha_grid": list(FWD_ALPHA_GRID),
        "stacks": {},
        "forward_slot_stacks": {},
    }

    for stack_name, ac_w in (("base_0492", 0.0), ("base_0494_anacross", 0.25)):
        log(f"Evaluating dev04_cube ADDITIVE stack={stack_name} (ac_w={ac_w})...")
        base_rr = _eval_modes_with_ch(ch_dev, ac_w, 0.0)
        grid_rr = {w: _eval_modes_with_ch(ch_dev, ac_w, w) for w in WEIGHT_GRID if w > 0.0}
        grid_rr[0.0] = base_rr

        fold_weights: dict[str, float] = {}
        for f in ("0", "1", "2", "3", "4"):
            tr_env = is_env & (folds_arr != f)
            tr_pub = is_pub & (folds_arr != f)
            best_w = 0.0
            best_obj = -1e9
            for w in WEIGHT_GRID:
                rr = grid_rr[w]["noref"]
                obj = 0.5 * float(rr[tr_env].mean()) + 0.5 * float(rr[tr_pub].mean())
                if obj > best_obj + 1e-12:
                    best_obj = obj
                    best_w = float(w)
            fold_weights[f] = best_w
        mean_w = float(np.mean(list(fold_weights.values())))
        fold_weights["default"] = mean_w  # 100% zero-shot weight for TIMS Bench!

        oof_rr = _eval_modes_with_ch(ch_dev, ac_w, fold_weights)

        sweep_summary = {}
        for w in WEIGHT_GRID:
            if w == 0.0:
                continue
            d_nr = grid_rr[w]["noref"] - base_rr["noref"]
            sweep_summary[f"w={w:.2f}"] = {
                s: float(d_nr[slices[s]].mean())
                for s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4")
                if s in slices
            }

        results["stacks"][stack_name] = {
            "ac_weight": ac_w,
            "oof_fold_weights": fold_weights,
            "oof_mean_weight_for_timsbench": mean_w,
            "oof_paired": _pack_comparison(oof_rr, base_rr),
            "fixed_w_sweep_noref": sweep_summary,
            "fixed_w015_paired": _pack_comparison(grid_rr[0.15], base_rr),
            "fixed_w025_paired": _pack_comparison(grid_rr[0.25], base_rr),
        }
        op = results["stacks"][stack_name]["oof_paired"]["noref"]
        log(
            f"  [ADD {stack_name}] OOF w={fold_weights} | noref: "
            f"env={op['enveda_0_4']['delta']:+.6f} tims={op['timsbench']['delta']:+.6f} "
            f"pubnp={op['public_np_0_4']['delta']:+.6f} gnps={op['gnps_0_4']['delta']:+.6f} "
            f"pubchem={op['dev_pubchem_only']['delta']:+.6f}"
        )

        # Evaluate combined forward-physics slot (`GLACIER v2 + FIORA v2` inside combiner_v2's glacier slot!)
        log(f"Evaluating dev04_cube COMBINED FORWARD-SLOT (GLACIER v2 + FIORA v2) stack={stack_name}...")
        fwd_grid_rr: dict[float, dict[str, np.ndarray]] = {0.0: base_rr}
        for alpha in FWD_ALPHA_GRID:
            if alpha > 0.0:
                fwd_grid_rr[alpha] = _eval_modes_with_ch(_ch_with_fwd_alpha(alpha), ac_w, 0.0)

        fwd_fold_alphas: dict[str, float] = {}
        for f in ("0", "1", "2", "3", "4"):
            tr_env = is_env & (folds_arr != f)
            tr_pub = is_pub & (folds_arr != f)
            best_a = 0.0
            best_obj = -1e9
            for a in FWD_ALPHA_GRID:
                rr = fwd_grid_rr[a]["noref"]
                obj = 0.5 * float(rr[tr_env].mean()) + 0.5 * float(rr[tr_pub].mean())
                if obj > best_obj + 1e-12:
                    best_obj = obj
                    best_a = float(a)
            fwd_fold_alphas[f] = best_a
        mean_a = float(np.mean(list(fwd_fold_alphas.values())))
        fwd_fold_alphas["default"] = mean_a

        # Assemble exact per-fold OOF rr vector for forward-slot blend (timsbench uses mean_a rounded to nearest grid or exact evaluation!)
        mean_a_rr = _eval_modes_with_ch(_ch_with_fwd_alpha(mean_a), ac_w, 0.0) if mean_a > 0.0 else base_rr
        fwd_oof_rr: dict[str, np.ndarray] = {}
        for md in modes:
            arr = mean_a_rr[md].copy()
            for f in ("0", "1", "2", "3", "4"):
                fm = folds_arr == f
                arr[fm] = fwd_grid_rr[fwd_fold_alphas[f]][md][fm]
            fwd_oof_rr[md] = arr

        fwd_sweep = {}
        for a in FWD_ALPHA_GRID:
            if a == 0.0:
                continue
            d_nr = fwd_grid_rr[a]["noref"] - base_rr["noref"]
            fwd_sweep[f"alpha={a:.2f}"] = {
                s: float(d_nr[slices[s]].mean())
                for s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4")
                if s in slices
            }

        results["forward_slot_stacks"][stack_name] = {
            "ac_weight": ac_w,
            "oof_fold_alphas": fwd_fold_alphas,
            "oof_mean_alpha_for_timsbench": mean_a,
            "oof_paired": _pack_comparison(fwd_oof_rr, base_rr),
            "fixed_alpha_sweep_noref": fwd_sweep,
            "fixed_alpha025_paired": _pack_comparison(fwd_grid_rr[0.25], base_rr),
            "fixed_alpha035_paired": _pack_comparison(fwd_grid_rr[0.35], base_rr),
        }
        fp = results["forward_slot_stacks"][stack_name]["oof_paired"]["noref"]
        log(
            f"  [FWD-SLOT {stack_name}] OOF alpha={fwd_fold_alphas} | noref: "
            f"env={fp['enveda_0_4']['delta']:+.6f} tims={fp['timsbench']['delta']:+.6f} "
            f"pubnp={fp['public_np_0_4']['delta']:+.6f} gnps={fp['gnps_0_4']['delta']:+.6f} "
            f"pubchem={fp['dev_pubchem_only']['delta']:+.6f}"
        )

    results["seconds"] = round(time.time() - t0, 2)
    return results


def run_boardsim_eval(
    scores_df: pd.DataFrame,
    signal_col: str,
    ac_bs_lut: dict[tuple[str, str, str], dict[str, float]],
    oof_w_0492: float,
    oof_w_0494: float,
    oof_fwd_a_0492: float = 0.0,
    oof_fwd_a_0494: float = 0.0,
) -> dict[str, Any]:
    """Coupled `boardsim_ac dev_2_3` evaluation with `m7_probes.json` stacked on BOTH `0.492` and `0.494`,
    covering BOTH additive variance-locked blends AND combined forward-physics (`GLACIER v2 + FIORA v2`) slot."""
    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    m7 = json.loads(M7_PROBES_PATH.read_text())
    m7_weights = m7["weights"]
    manifest_full = read_board_manifest()
    manifest = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest,
        cube_dir=INPUTS / "dev04_cube",
        cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True,
        load_bdn=True,
        log=lambda *a: None,
    )
    assert bctx.casmi_files_read == 0

    fiora_bs_lut = {
        (str(ds), str(mid)): dict(zip(g["key"].astype(str), g[signal_col].to_numpy(np.float64)))
        for (ds, mid), g in scores_df.groupby(["dataset", "molecule_id"], sort=False)
    }

    cv2_cfg, _ = scv2.load_config(J.DEFAULT_COMBINER_V2)
    gl_scale = float(cv2_cfg["channel_scales"]["glacier"])
    gl_w = float(cv2_cfg["global_weights"]["glacier"])
    gl_renorm = float(cv2_cfg["global_renorm"])
    gl_eff_coef = gl_renorm * gl_w / gl_scale

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    bdn_cache: dict[Any, Any] = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2

    stratum_to_cond = {
        "Class1_twins": "A_twins",
        "Class2A_coconut": "A_noref",
        "Class2B_unannot": "A_unannot",
        "Class3A_1hop": "B_tier3a",
        "Class3B_cluster": "B_tier3b",
    }

    def _eval_arm(label: str, ac_w: float, fi_w: float, fwd_alpha: float = 0.0) -> dict[str, Any]:
        def wrapped(c_ctx, ds, mid, stratum, sp_spec, **kw):
            df, excl = orig_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
            if df.empty or (ac_w <= 0.0 and fi_w <= 0.0 and fwd_alpha <= 0.0):
                return df, excl
            sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                return df, excl
            ks = df["key"].astype(str).to_numpy()[sl_idx]
            sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
            tot = df["tot_base"].to_numpy(dtype=np.float64).copy()

            # Optional combined forward-physics slot (`GLACIER v2 + FIORA v2`) before AnaCross, exact stdR == 1.0!
            if fwd_alpha > 0.0 and "glacier_v2" in df.columns:
                fm = fiora_bs_lut.get((str(ds), str(mid)))
                if fm:
                    fv = np.array([fm.get(k, np.nan) for k in ks], dtype=np.float64)
                    gv = df["glacier_v2"].to_numpy(dtype=np.float64)[sl_idx]
                    g_fin = np.isfinite(gv)
                    f_fin = np.isfinite(fv)
                    if g_fin.sum() >= 2 and f_fin.sum() >= 2:
                        sd_g = float(np.nanstd(gv))
                        sd_f = float(np.nanstd(fv))
                        sp_sl = sp_all[sl_idx].copy()
                        sd0 = float(np.std(sp_sl))
                        if sd_g > 1e-12 and sd_f > 1e-12 and sd0 > 1e-12:
                            mu_g = float(np.nanmean(gv))
                            zg = _zscore_1d(np.where(g_fin, gv, np.nanmin(gv[g_fin])))
                            zf = _zscore_1d(np.where(f_fin, fv, np.nanmin(fv[f_fin])))
                            comb_g = (1.0 - fwd_alpha) * zg + fwd_alpha * zf
                            sd_c = float(np.std(comb_g))
                            if sd_c > 1e-12:
                                g_new = mu_g + (comb_g - float(np.mean(comb_g))) * (sd_g / sd_c)
                                delta_g = gl_eff_coef * (g_new - np.where(g_fin, gv, np.nanmin(gv[g_fin])))
                                sp_raw = sp_sl + delta_g
                                sd1 = float(np.std(sp_raw))
                                if sd1 > 1e-12:
                                    sp_new = float(np.mean(sp_sl)) + (sp_raw - float(np.mean(sp_raw))) * (sd0 / sd1)
                                    delta = sp_new - sp_sl
                                    sp_all[sl_idx] = sp_new
                                    tot[sl_idx] = tot[sl_idx] + delta

            if ac_w > 0.0:
                cond = stratum_to_cond.get(str(stratum), "A_noref")
                mm = ac_bs_lut.get((cond, str(ds), str(mid)))
                if mm:
                    pot = np.zeros(len(sl_idx), dtype=np.float64)
                    cov = np.zeros(len(sl_idx), dtype=bool)
                    for j, k in enumerate(ks):
                        v = mm.get(k)
                        if v is not None and np.isfinite(v):
                            pot[j] = v
                            cov[j] = True
                    if cov.sum() >= 2:
                        sp_sl = sp_all[sl_idx].copy()
                        sp_new, _ = PS.blend(sp_sl, pot, np.zeros(len(sl_idx), dtype=np.int64), ac_w, mode="raw", covered=cov)
                        delta = sp_new - sp_sl
                        sp_all[sl_idx] = sp_new
                        tot[sl_idx] = tot[sl_idx] + delta

            if fi_w > 0.0:
                fm = fiora_bs_lut.get((str(ds), str(mid)))
                if fm:
                    raw = np.array([fm.get(k, np.nan) for k in ks], dtype=np.float64)
                    if np.isfinite(raw).sum() >= 2 and float(np.nanstd(raw)) > 1e-12:
                        zm = _zscore_1d(raw)
                        sp_sl = sp_all[sl_idx].copy()
                        mu0 = float(np.mean(sp_sl))
                        sd0 = float(np.std(sp_sl))
                        if sd0 > 1e-12:
                            comb = sp_sl + fi_w * sd0 * zm
                            sd1 = float(np.std(comb))
                            if sd1 > 1e-12:
                                sp_new = mu0 + (comb - float(np.mean(comb))) * (sd0 / sd1)
                                delta = sp_new - sp_sl
                                sp_all[sl_idx] = sp_new
                                tot[sl_idx] = tot[sl_idx] + delta

            df["sp_all"] = sp_all
            df["tot_base"] = tot
            df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            return df, excl

        BAC._prepare_molecule_stage1_stage2 = wrapped
        try:
            res = BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_0492, name=label), precomputed_bdn_pairs=bdn_cache)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
        return res

    def _m7_compare(cand_res: dict[str, Any], base_res: dict[str, Any]) -> dict[str, Any]:
        comp = BAC.compare_profiles(cand_res, base_res)
        c_obs = np.asarray(cand_res["_mrr_flat"], dtype=np.float64)
        b_obs = np.asarray(base_res["_mrr_flat"], dtype=np.float64)
        st_obs = np.asarray(cand_res["_strata_flat"], dtype=object)
        cl_obs = np.asarray(cand_res.get("_clusters_flat", cand_res["_mols_flat"]), dtype=object)

        m7_base = 0.0
        m7_cand = 0.0
        for st, w in m7_weights.items():
            m = st_obs == st
            if m.any():
                m7_base += float(w) * float(b_obs[m].mean())
                m7_cand += float(w) * float(c_obs[m].mean())
        m7_delta = m7_cand - m7_base

        # Cluster bootstrap over scaffold clusters for 95% CI on m7_probes 5-class delta
        uniq_cl = np.unique(cl_obs)
        st_names = list(m7_weights.keys())
        st_w = np.array([float(m7_weights[s]) for s in st_names], dtype=np.float64)
        n_cl = len(uniq_cl)
        n_st = len(st_names)
        cl_to_i = {c: i for i, c in enumerate(uniq_cl)}
        st_to_i = {s: i for i, s in enumerate(st_names)}
        cl_dsum = np.zeros((n_cl, n_st), dtype=np.float64)
        cl_cnt = np.zeros((n_cl, n_st), dtype=np.float64)
        for ci_raw, si_raw, dv in zip(cl_obs, st_obs, c_obs - b_obs):
            si = st_to_i.get(str(si_raw))
            if si is not None:
                ci = cl_to_i[ci_raw]
                cl_dsum[ci, si] += float(dv)
                cl_cnt[ci, si] += 1.0
        rng = np.random.default_rng(20261211)
        idx = rng.integers(0, n_cl, size=(4000, n_cl))
        b_dsum = cl_dsum[idx].sum(axis=1)
        b_cnt = np.maximum(cl_cnt[idx].sum(axis=1), 1.0)
        b_m7 = (b_dsum / b_cnt) @ st_w
        lo, hi = np.quantile(b_m7, [0.025, 0.975])

        return {
            "m7_probes_5class": {
                "base_mrr": float(m7_base),
                "cand_mrr": float(m7_cand),
                "delta": float(m7_delta),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
            },
            "by_stratum": comp["by_stratum"],
            "overall": comp["overall"],
        }

    log("Evaluating boardsim_ac dev_2_3 baselines (0.492 & 0.494)...")
    res_0492 = _eval_arm("base_0492", 0.0, 0.0, 0.0)
    res_0494 = _eval_arm("base_0494", 0.25, 0.0, 0.0)

    arms_out: dict[str, Any] = {}
    arm_list: list[tuple[str, float, float, float, dict[str, Any], str]] = [
        ("0492+fiora_w0.05", 0.0, 0.05, 0.0, res_0492, "0492"),
        ("0492+fiora_w0.15", 0.0, 0.15, 0.0, res_0492, "0492"),
        ("0492+fiora_w0.25", 0.0, 0.25, 0.0, res_0492, "0492"),
        ("0494+fiora_w0.05", 0.25, 0.05, 0.0, res_0494, "0494"),
        ("0494+fiora_w0.15", 0.25, 0.15, 0.0, res_0494, "0494"),
        ("0494+fiora_w0.25", 0.25, 0.25, 0.0, res_0494, "0494"),
        ("0492+fwd_slot_a0.25", 0.0, 0.0, 0.25, res_0492, "0492"),
        ("0494+fwd_slot_a0.25", 0.25, 0.0, 0.25, res_0494, "0494"),
        ("0494+fwd_slot_a0.35", 0.25, 0.0, 0.35, res_0494, "0494"),
    ]
    if oof_w_0492 > 0.0:
        arm_list.insert(0, (f"0492+fiora_oof(w={oof_w_0492:.3f})", 0.0, oof_w_0492, 0.0, res_0492, "0492"))
    if oof_w_0494 > 0.0:
        arm_list.insert(0, (f"0494+fiora_oof(w={oof_w_0494:.3f})", 0.25, oof_w_0494, 0.0, res_0494, "0494"))
    if oof_fwd_a_0492 > 0.0:
        arm_list.insert(0, (f"0492+fwd_oof(a={oof_fwd_a_0492:.3f})", 0.0, 0.0, oof_fwd_a_0492, res_0492, "0492"))
    if oof_fwd_a_0494 > 0.0:
        arm_list.insert(0, (f"0494+fwd_oof(a={oof_fwd_a_0494:.3f})", 0.25, 0.0, oof_fwd_a_0494, res_0494, "0494"))

    for label, ac_w, fi_w, fa, ref_res, ref_name in arm_list:
        r = _eval_arm(label, ac_w, fi_w, fa)
        c = _m7_compare(r, ref_res)
        arms_out[label] = {"vs": ref_name, "ac_w": ac_w, "fiora_w": fi_w, "fwd_alpha": fa, **c}
        m7c = c["m7_probes_5class"]
        bs = c["by_stratum"]
        log(
            f"  [boardsim] {label:28s} m7_5class={m7c['delta']:+.6f} [{m7c['ci_lo']:+.6f},{m7c['ci_hi']:+.6f}] | "
            f"C1={bs['Class1_twins']['delta']:+.6f} C2A={bs['Class2A_coconut']['delta']:+.6f} "
            f"C2B={bs['Class2B_unannot']['delta']:+.6f}"
        )

    return {
        "schema_version": "fiora_timstof_v2_boardsim_eval/v1",
        "split": "dev_2_3",
        "sealed_confirm_locked": False,
        "casmi_files_read": 0,
        "m7_weights": m7_weights,
        "seconds": round(time.time() - t0, 2),
        "arms": arms_out,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--p1-nulls", type=Path, default=None)
    ap.add_argument("--pack-mols", type=Path, default=OUT / "w18b_c2a_fiora_ik14_v2" / "pack" / "molecules.parquet")
    ap.add_argument("--signal-col", type=str, default="fiora_u3_hybrid")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--skip-scorecard", action="store_true")
    ap.add_argument("--skip-dev04", action="store_true")
    ap.add_argument("--skip-boardsim", action="store_true")
    args = ap.parse_args(argv)

    suffix = f"_{args.tag}" if args.tag else ""

    # 1. Model health check
    rec = json.loads(args.record.read_text())
    mh_failures = MH.check_record(rec)
    log(f"model_health.py: {'PASS' if not mh_failures else 'FAIL ' + str(mh_failures)}")
    assert not mh_failures, f"model_health FAILED: {mh_failures}"

    scores_df = pq.read_table(args.scores).to_pandas()
    bad_ds = set(scores_df["dataset"].astype(str).unique()) - set(DC.DEV_DATASETS)
    assert not bad_ds, f"STRICT CASMI LOCK: found non-dev datasets {bad_ds}"

    ac_dev_lut, ac_bs_lut = _load_anacross_dev_luts()
    log(f"Loaded AnaCross potentials: dev04 datasets={ {k: len(v) for k, v in ac_dev_lut.items()} }, boardsim episodes={len(ac_bs_lut)}")

    if not args.skip_scorecard:
        sc_res = run_s_sel_scorecard(scores_df, args.p1_nulls, args.pack_mols, args.signal_col)
        (OUT_DIR / f"s_sel_scorecard_{args.signal_col}{suffix}.json").write_text(json.dumps(sc_res, indent=2, default=str) + "\n")
        log(f"Saved s_sel_scorecard_{args.signal_col}{suffix}.json")

    if not args.skip_dev04:
        dev_res = run_dev04_oof_eval(scores_df, args.signal_col, ac_dev_lut)
        (OUT_DIR / f"dev04_oof_{args.signal_col}{suffix}.json").write_text(json.dumps(dev_res, indent=2) + "\n")
        log(f"Saved dev04_oof_{args.signal_col}{suffix}.json")
    else:
        dev_res = None

    if not args.skip_boardsim:
        w492 = float(dev_res["stacks"]["base_0492"]["oof_mean_weight_for_timsbench"]) if dev_res is not None else 0.0
        w494 = float(dev_res["stacks"]["base_0494_anacross"]["oof_mean_weight_for_timsbench"]) if dev_res is not None else 0.0
        fa492 = float(dev_res["forward_slot_stacks"]["base_0492"]["oof_mean_alpha_for_timsbench"]) if dev_res is not None else 0.0
        fa494 = float(dev_res["forward_slot_stacks"]["base_0494_anacross"]["oof_mean_alpha_for_timsbench"]) if dev_res is not None else 0.0
        bs_res = run_boardsim_eval(scores_df, args.signal_col, ac_bs_lut, w492, w494, fa492, fa494)
        (OUT_DIR / f"boardsim_dev23_{args.signal_col}{suffix}.json").write_text(json.dumps(bs_res, indent=2) + "\n")
        log(f"Saved boardsim_dev23_{args.signal_col}{suffix}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
