"""Zero-CU offline evaluation suite for Stage A (public MSAlign) & Stage B (MSAlign-timsTOF).

Strict locks:
  - ZERO CASMI / `sealed_1_3` / `final_slice_t1.txt` reads.
  - `is_dev04 == True` (`DEV_DATASETS`, folds 0-4) and `boardsim_ac` split `dev_2_3` ONLY.
  - `stdR == 1.0`, `0%` prior shrinkage, `flare_v1` intact, `w >= 0`, NO prior refit!
  - `timsbench` 100% zero-shot holdout (NEVER used to fit blend weight!).

Reports:
  1. `model_health.py` audit on `.record.json`.
  2. `orth_s0_scorecard` on `S_sel` (and `S_conf` if `--population both`):
     `P1`, `P2`, `P3 blind`, `P3 stereo`, `Spearman r vs B_full/B_neural`, `1 - R^2_nl`, `ΔNLL_⊥`.
  3. Exact `exposure_did` vs `flare_v2` (matching `pipeline/orth_anacross/score_s_sel.py`).
  4. Strictly nested 5-fold OOF (`enveda_0_4`, `timsbench`, `public_np_0_4`, `gnps_0_4`,
     `dev_pubchem_only`, `dev_0_4` across `noref`, `twins`, `nolib`) stacked on BOTH:
       - `0.492` (`wave_d_s4_t1a_v2_t1c + W13-C1 w=0.015`), and
       - `0.494` (`w15_0492_anacross`, when `--anacross-scores` is provided).
  5. `boardsim_ac dev_2_3` with `pipeline/results/w16_probe_calibration/m7_probes.json`
     (`Class1_twins`, `Class2A_coconut`, `Class2B_unannot`, overall 5-class MRR + 95% CI).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

from pipeline import model_health as MH
from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import cube_hooks as CH
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.evaluation import orthogonal_scorecard as OS
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.orth_anacross import score_s_sel as SS
from pipeline.paths import INPUTS, OUT, ROOT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend

M7_PROBES_PATH = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paired_boot_wlt(diff: np.ndarray, *, n_boot: int = 10000, seed: int = 20261211) -> dict[str, Any]:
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
        "delta": mean,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _exposure_categories_from_train_pack(train_mols_parquet: Path, keys: list[str]) -> np.ndarray:
    """Classify each candidate key as train_pos / train_neg_only / unseen wrt train_pack."""
    mt = pq.read_table(train_mols_parquet, columns=["ik14", "is_real_pos"]).to_pandas()
    pos = set(mt.loc[mt["is_real_pos"].astype(bool), "ik14"].astype(str).str[:14])
    neg = set(mt.loc[~mt["is_real_pos"].astype(bool), "ik14"].astype(str).str[:14]) - pos
    return np.array(
        ["train_pos" if k[:14] in pos else ("train_neg_only" if k[:14] in neg else "unseen") for k in keys],
        dtype=object,
    )


def _compute_tanimoto_to_answer_bins(U: OS.Universe) -> np.ndarray:
    """Exact Morgan-2 2048 Tanimoto-to-answer bins matching score_s_sel.py."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    smis = U.rows["smiles"].astype(str).tolist()
    uniq = list(dict.fromkeys(smis))
    fp_lut: dict[str, Any] = {}
    for s in uniq:
        m = Chem.MolFromSmiles(s)
        fp_lut[s] = gen.GetFingerprint(m) if m is not None else None
    tan = np.full(len(U.rows), np.nan, dtype=np.float64)
    for g in range(U.n_molecules):
        a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
        fp_ans = fp_lut.get(smis[int(U.answer_idx[g])])
        if fp_ans is None:
            continue
        for r in range(a, z):
            fp_c = fp_lut.get(smis[r])
            if fp_c is not None:
                tan[r] = float(DataStructs.TanimotoSimilarity(fp_ans, fp_c))
    return np.digitize(np.nan_to_num(tan, nan=-1.0), [0.2, 0.35, 0.5, 0.65, 0.8])


def _spearman_vs_basis(U: OS.Universe, sig_arr: np.ndarray) -> dict[str, float]:
    """Within-set z-scored Spearman correlation against each B_neural channel and B_full linear composite."""
    out: dict[str, float] = {}
    # Within-molecule z-score of signal
    z_sig = np.full(len(sig_arr), np.nan, dtype=np.float64)
    for g in range(U.n_molecules):
        a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
        v = sig_arr[a:z]
        fin = np.isfinite(v)
        if fin.sum() >= 2 and float(np.std(v[fin])) > 1e-12:
            z_sig[a:z] = (v - np.mean(v[fin])) / np.std(v[fin])

    b_neural = OS.basis_members(U.registry, "B_neural")
    z_chans = []
    for ch in b_neural:
        if ch not in U.rows.columns:
            continue
        cv = U.rows[ch].to_numpy(dtype=np.float64)
        zc = np.full(len(cv), np.nan, dtype=np.float64)
        for g in range(U.n_molecules):
            a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
            v = cv[a:z]
            fin = np.isfinite(v)
            if fin.sum() >= 2 and float(np.std(v[fin])) > 1e-12:
                zc[a:z] = (v - np.mean(v[fin])) / np.std(v[fin])
        ok = np.isfinite(z_sig) & np.isfinite(zc)
        out[ch] = float(stats.spearmanr(z_sig[ok], zc[ok]).statistic) if ok.sum() >= 10 else float("nan")
        z_chans.append(np.nan_to_num(zc, nan=0.0))

    # Mean B_neural composite & B_full proxy (mean of all B_full channels + prior)
    if z_chans:
        bn_comp = np.mean(np.stack(z_chans, axis=0), axis=0)
        ok = np.isfinite(z_sig)
        out["B_neural_mean"] = float(stats.spearmanr(z_sig[ok], bn_comp[ok]).statistic)

    b_full_chans = OS.basis_members(U.registry, "B_full")
    off = OS.basis_offset(U.registry, "B_full")
    zf_list = []
    for ch in b_full_chans + ([off] if off else []):
        if ch not in U.rows.columns:
            continue
        cv = U.rows[ch].to_numpy(dtype=np.float64)
        zc = np.full(len(cv), np.nan, dtype=np.float64)
        for g in range(U.n_molecules):
            a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
            v = cv[a:z]
            fin = np.isfinite(v)
            if fin.sum() >= 2 and float(np.std(v[fin])) > 1e-12:
                zc[a:z] = (v - np.mean(v[fin])) / np.std(v[fin])
        zf_list.append(np.nan_to_num(zc, nan=0.0))
    if zf_list:
        bf_comp = np.mean(np.stack(zf_list, axis=0), axis=0)
        ok = np.isfinite(z_sig)
        out["B_full_mean"] = float(stats.spearmanr(z_sig[ok], bf_comp[ok]).statistic)
    return out


def evaluate_scorecard_population(
    scores_df: pd.DataFrame,
    p1_df: pd.DataFrame | None,
    p2_df: pd.DataFrame | None,
    train_mols_parquet: Path,
    *,
    population: str,
    score_col: str = "real",
    blind_col: str | None = "blind",
    stereo_col: str | None = "stereo",
    p1_col: str = "score",
    p2_col: str = "score",
    name: str = "msalign_timstof",
    n_knockoffs: int = 20,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run full orth_s0_scorecard + exposure_did + Spearman correlation on `sel` or `conf`."""
    _log(f"[{name}] Running orth_s0_scorecard on population={population!r} (col={score_col})...")
    if population == "sel":
        U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    elif population == "conf":
        U = OS.load_dev04_universe(population="all", exclude_inspected=True).restrict("conf")
    else:
        U = OS.load_dev04_universe(population="all", exclude_inspected=True)
    assert U.provenance["n_external_check_rows_loaded"] == 0
    assert U.manifest is not None and U.manifest.to_json()["n_locked_paths_opened"] == 0

    sig_frame = scores_df[list(OS.KEY_COLS)].copy()
    sig_frame["score"] = scores_df[score_col].to_numpy(dtype=np.float64)

    blind_frame = None
    if blind_col is not None and blind_col in scores_df.columns:
        blind_frame = scores_df[list(OS.KEY_COLS)].copy()
        blind_frame["score"] = scores_df[blind_col].to_numpy(dtype=np.float64)

    stereo_frame = None
    if stereo_col is not None and stereo_col in scores_df.columns:
        stereo_frame = scores_df[list(OS.KEY_COLS)].copy()
        stereo_frame["score"] = scores_df[stereo_col].to_numpy(dtype=np.float64)

    null_in = None
    if p1_df is not None and len(p1_df) > 0 and p1_col in p1_df.columns:
        null_in = p1_df[list(OS.KEY_COLS) + ["donor_molecule_id"]].copy()
        null_in["score"] = p1_df[p1_col].to_numpy(dtype=np.float64)

    twin_in = None
    if p2_df is not None and len(p2_df) > 0 and p2_col in p2_df.columns:
        twin_in = p2_df[["dataset", "spectrum_molecule_id", "candidate_key"]].copy()
        twin_in["score"] = p2_df[p2_col].to_numpy(dtype=np.float64)

    sc_res = OS.evaluate_signal(
        U,
        sig_frame,
        name=name,
        null_scores=null_in,
        twin_scores=twin_in,
        blind_scores=blind_frame,
        stereo_scores=stereo_frame,
        n_knockoffs=n_knockoffs,
        n_boot=n_boot,
        seed=20261211,
        log=_log,
    )

    aligned = U.align(sig_frame, "score")
    sp_corr = _spearman_vs_basis(U, aligned)

    # Exact exposure_did vs flare_v2
    ex = U.rows[["dataset", "molecule_id", "is_answer", "scaffold_group_id"]].copy()
    ex["exposure"] = _exposure_categories_from_train_pack(train_mols_parquet, U.rows["key"].astype(str).tolist())
    ex["tbin"] = _compute_tanimoto_to_answer_bins(U)
    ex["sig"] = aligned
    ex["flare_v2"] = U.rows["flare_v2"].to_numpy(dtype=np.float64)
    ex["molecule_id"] = ex["dataset"].astype(str) + "|" + ex["molecule_id"].astype(str)
    exp_did = SS.exposure_did(ex, "sig", "flare_v2", n_boot=n_boot)
    exp_counts = {k: int(v) for k, v in ex.loc[~ex["is_answer"].astype(bool), "exposure"].value_counts().items()}

    # Concise summary headline
    bf_nat = sc_res["axis_c"]["B_full|native|S"]["union"]["population"]
    bf_rn = sc_res["axis_c"]["B_full|rank_normal|S"]["union"]["population"]
    bs_nat = sc_res["axis_c"]["B_spec|native|S"]["union"]["population"]
    tp_did = exp_did.get("train_pos", {}).get("did_signal_minus_control", {})
    _log(
        f"[{name} | {population}] B_full_nat NP_eq={bf_nat['np_eq']['point']:+.5f} "
        f"[{bf_nat['np_eq']['lo']:+.5f},{bf_nat['np_eq']['hi']:+.5f}] | "
        f"env={bf_nat['enveda_0_4']['point']:+.5f} tims={bf_nat['timsbench']['point']:+.5f} "
        f"pubnp={bf_nat['public_np_0_4']['point']:+.5f} gnps={bf_nat['gnps_0_4']['point']:+.5f} | "
        f"r_Bfull={sp_corr.get('B_full_mean', float('nan')):.3f} r_ens4={sp_corr.get('ranker_ens4', float('nan')):.3f} | "
        f"exp_DiD={tp_did.get('mean_dz')} ({exp_did['gate']['status_strict']})"
    )

    return {
        "population": population,
        "score_col": score_col,
        "spearman_vs_basis": sp_corr,
        "exposure_counts": exp_counts,
        "exposure_did_vs_flare_v2": exp_did,
        "scorecard": sc_res,
        "locked_paths_opened": int(U.manifest.to_json()["n_locked_paths_opened"]),
    }


def _load_w13_lut(ds_set: set[str]) -> dict[str, dict[tuple[str, str, int], tuple[float, float]]]:
    w13 = pq.read_table(
        INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
    ).to_pandas()
    w13 = w13[w13["dataset"].isin(ds_set)]
    return {
        str(ds): {
            (m, k, int(r)): (float(a), float(b))
            for m, k, r, a, b in zip(
                g["molecule_id"].astype(str),
                g["key"].astype(str),
                g["orig_row"].astype(np.int64),
                g["h2"],
                g["h1_bce"],
            )
        }
        for ds, g in w13.groupby("dataset", sort=False)
    }


def _build_score_lut(df: pd.DataFrame, col: str) -> dict[str, dict[tuple[str, str, int], float]]:
    return {
        str(ds): {
            (m, k, int(r)): float(v)
            for m, k, r, v in zip(
                g["molecule_id"].astype(str),
                g["key"].astype(str),
                g["orig_row"].astype(np.int64),
                g[col],
            )
        }
        for ds, g in df.groupby("dataset", sort=False)
    }


def run_nested_oof_dev04_and_boardsim(
    scores_df: pd.DataFrame,
    *,
    score_col: str = "real",
    anacross_df: pd.DataFrame | None = None,
    weight_grid: tuple[float, ...] = (0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35),
    run_boardsim: bool = True,
) -> dict[str, Any]:
    """Strictly nested 5-fold OOF (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`, `timsbench` zero-shot holdout)
    stacked on BOTH `0.492` (`wave_d_s4_t1a_v2_t1c + W13-C1 w=0.015`) AND `0.494` (`+ F7-AnaCross w=0.25`).
    """
    t0 = time.time()
    # Strict dev04-only lock
    bad = set(scores_df["dataset"].astype(str).unique()) - set(DC.DEV_DATASETS)
    if bad:
        raise PermissionError(f"STRICT CASMI LOCK: refused non-dev dataset(s) {sorted(bad)}")

    cube = INPUTS / "dev04_cube"
    _, mols, base_df, channels = DC.load_cube(cube)
    ds_set = set(DC.DEV_DATASETS)
    mols_dev = mols.loc[mols["dataset"].isin(ds_set) & mols["is_dev04"].astype(bool)].reset_index(drop=True)
    dev_pairs = set(zip(mols_dev["dataset"].astype(str), mols_dev["molecule_id"].astype(str)))
    base_dev = base_df.loc[
        [(str(d), str(m)) in dev_pairs for d, m in zip(base_df["dataset"], base_df["molecule_id"])]
    ].reset_index(drop=True)
    ch_dev = {
        k: v.loc[v["dataset"].isin(ds_set)].reset_index(drop=True) if "dataset" in v.columns else v
        for k, v in channels.items()
    }
    base_arr = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)
    w13_lut = _load_w13_lut(ds_set)
    sig_lut = _build_score_lut(scores_df, score_col)
    ac_lut = _build_score_lut(anacross_df, "pot" if "pot" in anacross_df.columns else "real") if anacross_df is not None else None

    def make_hook(ac_w: float, sig_w_by_fold: dict[str, float] | float):
        def _hook(ds: str, ctx: dict[str, Any]):
            tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            cand = ctx["candidates"]
            sl_idx = np.flatnonzero(CH.shortlist_mask(len(cand), ctx))
            if len(sl_idx) == 0:
                return tot, lib_v, cut_v
            mids = cand["molecule_id"].astype(str).to_numpy()
            keys = cand["key"].astype(str).to_numpy()
            rows = cand["orig_row"].to_numpy(dtype=np.int64)
            mol_sl = np.asarray(ctx["mol_arr"], dtype=np.int64)[sl_idx]
            n_mol = len(ctx["mols"])
            tot = np.asarray(tot, dtype=np.float64).copy()

            # 1. Exact 0.492 base: uniform W13-C1 v2 (w=0.015, h1=0.25, stdR==1.0, 0% prior shrinkage)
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

            # 2. Optional 0.494 base: F7-AnaCross (w=0.25, raw, stdR==1.0, skipped when nolib)
            mode_ref = ctx.get("mode_reference", "noref")
            if ac_w > 0.0 and ac_lut is not None and mode_ref is not None:
                ds_ac = ac_lut.get(str(ds), {})
                pot = np.zeros(len(sl_idx), dtype=np.float64)
                cov = np.zeros(len(sl_idx), dtype=bool)
                for j, r in enumerate(sl_idx):
                    v = ds_ac.get((mids[r], keys[r], int(rows[r])))
                    if v is not None and np.isfinite(v):
                        pot[j] = v
                        cov[j] = True
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_new, _ = PS.blend(sp_base, pot, mol_sl, ac_w, mode="raw", covered=cov)
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)

            # 3. Stack MSAlign-timsTOF (variance-locked stdR == 1.0, 0% prior shrinkage, w >= 0!)
            ds_sig = sig_lut.get(str(ds), {})
            w_val = float(sig_w_by_fold) if isinstance(sig_w_by_fold, (int, float)) else 0.0
            if ds_sig and w_val > 0.0:
                sv = np.full(len(sl_idx), np.nan, dtype=np.float64)
                for j, r in enumerate(sl_idx):
                    v = ds_sig.get((mids[r], keys[r], int(rows[r])))
                    if v is not None and np.isfinite(v):
                        sv[j] = v
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_new = sp_base.copy()
                for m in range(n_mol):
                    sel = mol_sl == m
                    if not sel.any():
                        continue
                    z_m = _zscore_1d(sv[sel])
                    # Variance-locked blend (stdR == 1.0 exact, 0% prior shrinkage!)
                    sb = sp_base[sel]
                    mu_b = float(np.mean(sb))
                    sd_b = float(np.std(sb))
                    if sd_b > 1e-12 and float(np.std(z_m)) > 1e-12:
                        mix = (sb - mu_b) / sd_b + w_val * z_m
                        sd_mix = float(np.std(mix))
                        if sd_mix > 1e-12:
                            sp_new[sel] = mu_b + sd_b * (mix - float(np.mean(mix))) / sd_mix
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)

            return tot, lib_v, cut_v

        return _hook

    slices = J.build_slice_masks(mols_dev, tier="dev04")
    want_slices = [
        "enveda_0_4",
        "timsbench",
        "public_np_0_4",
        "np_0_4",
        "gnps_0_4",
        "dev_0_4",
        "dev_pubchem_only",
    ]
    modes = ("noref", "twins", "nolib")
    mol_folds = mols_dev["fold"].astype(str).to_numpy()
    mol_ds = mols_dev["dataset"].astype(str).to_numpy()

    bases: list[tuple[str, float]] = [("base_0492", 0.0)]
    if ac_lut is not None:
        bases.append(("base_0494", 0.25))

    dev04_results: dict[str, Any] = {}
    chosen_oof_weights: dict[str, dict[str, float]] = {}

    for base_name, ac_w in bases:
        _log(f"[dev04_cube] Evaluating {base_name} weight grid {list(weight_grid)}...")
        grid_ev: dict[float, pd.DataFrame] = {}
        for w in weight_grid:
            ev, _ = J._evaluate_arrangement_on_cube(
                mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=modes, hook=make_hook(ac_w, w), cube_dir=cube
            )
            grid_ev[w] = ev

        ev0 = grid_ev[0.0]
        base_abs = {
            mode: {
                s: float(np.nan_to_num(ev0[f"rr_{mode}"].to_numpy(dtype=np.float64), nan=0.0)[slices[s]].mean())
                for s in want_slices
                if s in slices
            }
            for mode in modes
        }

        # Strictly nested 5-fold OOF weight selection:
        # For each outer fold f in 0..4, choose w >= 0 maximizing equal-weighted (enveda_0_4 + public_np_0_4)
        # noref MRR on outer-train folds != f (timsbench is 100% excluded from weight selection -> zero-shot holdout!).
        oof_w: dict[str, float] = {}
        for f in OS.DEV_FOLDS:
            tr_env = (mol_ds == "enveda_natural_products") & (mol_folds != f)
            tr_pub = (mol_ds == "public_natural_products") & (mol_folds != f)
            best_w = 0.0
            best_obj = -1e9
            for w in weight_grid:
                rr = np.nan_to_num(grid_ev[w]["rr_noref"].to_numpy(dtype=np.float64), nan=0.0)
                obj = 0.5 * float(rr[tr_env].mean()) + 0.5 * float(rr[tr_pub].mean())
                if obj > best_obj + 1e-12:
                    best_obj = obj
                    best_w = float(w)
            oof_w[f] = best_w
        # timsbench zero-shot uses median of the 5 OOF fold weights (never tuned on timsbench!)
        med_w = float(np.median(list(oof_w.values())))
        chosen_oof_weights[base_name] = {**oof_w, "timsbench_zeroshot_w": med_w}

        # Assemble exact nested OOF per-molecule RR table
        oof_rr: dict[str, np.ndarray] = {}
        for mode in modes:
            arr = np.zeros(len(mols_dev), dtype=np.float64)
            for i in range(len(mols_dev)):
                w_use = med_w if mol_ds[i] == "timsbench_plant_standards" else oof_w[mol_folds[i]]
                arr[i] = float(np.nan_to_num(grid_ev[w_use][f"rr_{mode}"].iloc[i], nan=0.0))
            oof_rr[mode] = arr

        oof_vs_base: dict[str, Any] = {}
        for mode in modes:
            r0 = np.nan_to_num(ev0[f"rr_{mode}"].to_numpy(dtype=np.float64), nan=0.0)
            diff = oof_rr[mode] - r0
            oof_vs_base[mode] = {
                s: _paired_boot_wlt(diff[slices[s]], n_boot=10000, seed=20261211 + idx)
                for idx, s in enumerate(want_slices)
                if s in slices
            }

        # Also record each fixed-weight sweep summary (noref) for diagnostic transparency
        sweep_summary = {}
        for w in weight_grid:
            if w == 0.0:
                continue
            r0 = np.nan_to_num(ev0["rr_noref"].to_numpy(dtype=np.float64), nan=0.0)
            r1 = np.nan_to_num(grid_ev[w]["rr_noref"].to_numpy(dtype=np.float64), nan=0.0)
            d = r1 - r0
            sweep_summary[f"w={w:.3f}"] = {
                s: _paired_boot_wlt(d[slices[s]], n_boot=2000, seed=20261211 + idx)
                for idx, s in enumerate(("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_pubchem_only", "dev_0_4"))
                if s in slices
            }

        dev04_results[base_name] = {
            "baseline_mrr": base_abs,
            "oof_fold_weights": chosen_oof_weights[base_name],
            "nested_oof_vs_base": oof_vs_base,
            "fixed_weight_sweep_noref": sweep_summary,
        }
        nr = oof_vs_base["noref"]
        _log(
            f"[dev04 OOF vs {base_name}] w={oof_w} (tims={med_w}) | noref: "
            f"env={nr['enveda_0_4']['delta']:+.5f} [{nr['enveda_0_4']['ci_lo']:+.5f},{nr['enveda_0_4']['ci_hi']:+.5f}] "
            f"tims={nr['timsbench']['delta']:+.5f} pubnp={nr['public_np_0_4']['delta']:+.5f} "
            f"gnps={nr['gnps_0_4']['delta']:+.5f} pubonly={nr['dev_pubchem_only']['delta']:+.5f}"
        )

    out: dict[str, Any] = {
        "schema": "msalign_timstof_dev04_oof/v1",
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "stdR_locked": 1.0,
        "prior_shrinkage": 0.0,
        "flare_v1_intact": True,
        "dev04_cube": dev04_results,
        "seconds": round(time.time() - t0, 2),
    }

    if run_boardsim:
        out["boardsim_ac_dev_2_3"] = run_boardsim_m7_eval(
            scores_df,
            score_col=score_col,
            anacross_df=anacross_df,
            oof_weights=chosen_oof_weights,
        )
    return out


def run_boardsim_m7_eval(
    scores_df: pd.DataFrame,
    *,
    score_col: str = "real",
    anacross_df: pd.DataFrame | None = None,
    oof_weights: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Evaluate strictly nested OOF on `boardsim_ac dev_2_3` weighted by `m7_probes.json`."""
    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    m7 = json.loads(M7_PROBES_PATH.read_text(encoding="utf-8"))
    w5 = m7["weights"]
    w6 = m7["weights_6class"]

    manifest_full = read_board_manifest()
    manifest = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    cube_dir = INPUTS / "dev04_cube"
    bctx = BAC.BoardSimContext(
        manifest,
        cube_dir=cube_dir,
        cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True,
        load_bdn=True,
        log=lambda *a: None,
    )
    mol_fold_map = {
        (str(r.dataset), str(r.molecule_id)): str(r.fold)
        for r in manifest[["dataset", "molecule_id", "fold"]].itertuples(index=False)
    }

    sig_lut = {
        (str(ds), str(mid)): dict(zip(g["key"].astype(str), g[score_col].to_numpy(np.float64)))
        for (ds, mid), g in scores_df.groupby(["dataset", "molecule_id"], sort=False)
    }
    ac_lut = (
        {
            (str(ds), str(mid)): dict(zip(g["key"].astype(str), g["pot" if "pot" in g.columns else "real"].to_numpy(np.float64)))
            for (ds, mid), g in anacross_df.groupby(["dataset", "molecule_id"], sort=False)
        }
        if anacross_df is not None
        else None
    )

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    bdn_pairs: dict[Any, Any] = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2

    def _eval_with_hooks(label: str, ac_w: float, fold_w: dict[str, float] | None):
        def wrapped(c_ctx, ds, mid, stratum, sp_spec, **kw):
            df, excl = orig_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
            if df.empty:
                return df, excl
            sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                return df, excl
            ks = df["key"].astype(str).to_numpy()[sl_idx]
            sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
            tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
            if ac_w > 0.0 and ac_lut is not None:
                mm = ac_lut.get((str(ds), str(mid)))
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
            if fold_w is not None:
                f = mol_fold_map.get((str(ds), str(mid)))
                w_m = float(fold_w["timsbench_zeroshot_w"]) if str(ds) == "timsbench_plant_standards" else float(fold_w.get(str(f), 0.0))
                if w_m > 0.0:
                    mm = sig_lut.get((str(ds), str(mid)))
                    if mm:
                        sv = np.array([mm.get(k, np.nan) for k in ks], dtype=np.float64)
                        z_m = _zscore_1d(sv)
                        sb = sp_all[sl_idx].copy()
                        mu_b, sd_b = float(np.mean(sb)), float(np.std(sb))
                        if sd_b > 1e-12 and float(np.std(z_m)) > 1e-12:
                            mix = (sb - mu_b) / sd_b + w_m * z_m
                            sd_mix = float(np.std(mix))
                            if sd_mix > 1e-12:
                                sp_new = mu_b + sd_b * (mix - float(np.mean(mix))) / sd_mix
                                delta = sp_new - sb
                                sp_all[sl_idx] = sp_new
                                tot[sl_idx] = tot[sl_idx] + delta
            df["sp_all"] = sp_all
            df["tot_base"] = tot
            df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            return df, excl

        BAC._prepare_molecule_stage1_stage2 = wrapped
        try:
            return BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_0492, name=label), precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep

    def _m7_compare(res_arm: dict[str, Any], res_base: dict[str, Any]) -> dict[str, Any]:
        comp = BAC.compare_profiles(res_arm, res_base)
        bs = comp["by_stratum"]
        m7_5_base = sum(float(w5[s]) * float(bs[s]["mean_base"]) for s in BAC.STRATA)
        m7_5_arm = sum(float(w5[s]) * float(bs[s]["mean_cand"]) for s in BAC.STRATA)
        m7_5_delta = m7_5_arm - m7_5_base
        m7_6_delta = sum(float(w6[s]) * float(bs[s]["delta"]) for s in BAC.STRATA)
        # Exact cluster-paired bootstrap 95% CI on m7_probes 5-class weighted MRR
        m_c = np.asarray(res_arm["_mrr_flat"], dtype=np.float64)
        m_b = np.asarray(res_base["_mrr_flat"], dtype=np.float64)
        st = np.asarray(res_arm["_strata_flat"], dtype=str)
        cl = np.asarray(res_arm.get("_clusters_flat", res_arm["_mols_flat"]), dtype=str)
        diff_rr = m_c - m_b
        st_cnt = {s: max(1, int((st == s).sum())) for s in BAC.STRATA}
        obs_w = np.array([float(w5[s]) / st_cnt[s] for s in st], dtype=np.float64)
        df_c = pd.DataFrame({"d": diff_rr * obs_w, "cl": cl})
        g_d = df_c.groupby("cl")["d"].sum().to_numpy()
        rng = np.random.default_rng(20261211)
        k = len(g_d)
        ix = rng.integers(0, k, size=(10000, k))
        boots = g_d[ix].sum(axis=1)
        ci_m7 = {
            "delta": float(g_d.sum()),
            "ci_lo": float(np.quantile(boots, 0.025)),
            "ci_hi": float(np.quantile(boots, 0.975)),
            "n_clusters": int(k),
        }
        return {
            "m7_probes_5class": {
                "base": m7_5_base,
                "cand": m7_5_arm,
                "delta": m7_5_delta,
                "cluster_boot_ci": ci_m7,
            },
            "m7_probes_6class_delta": m7_6_delta,
            "by_stratum": bs,
            "overall": comp["overall"],
        }

    arms: dict[str, Any] = {}
    res_0492 = _eval_with_hooks("0492_base", 0.0, None)
    res_0492_plus = _eval_with_hooks("0492_plus_msalign", 0.0, oof_weights["base_0492"])
    arms["vs_0492"] = _m7_compare(res_0492_plus, res_0492)
    c492 = arms["vs_0492"]
    _log(
        f"[boardsim m7 vs 0.492] 5-class={c492['m7_probes_5class']['delta']:+.5f} | "
        f"C1={c492['by_stratum']['Class1_twins']['delta']:+.5f} "
        f"C2A={c492['by_stratum']['Class2A_coconut']['delta']:+.5f} "
        f"C2B={c492['by_stratum']['Class2B_unannot']['delta']:+.5f}"
    )

    if ac_lut is not None and "base_0494" in oof_weights:
        res_0494 = _eval_with_hooks("0494_base", 0.25, None)
        res_0494_plus = _eval_with_hooks("0494_plus_msalign", 0.25, oof_weights["base_0494"])
        arms["vs_0494"] = _m7_compare(res_0494_plus, res_0494)
        c494 = arms["vs_0494"]
        _log(
            f"[boardsim m7 vs 0.494] 5-class={c494['m7_probes_5class']['delta']:+.5f} | "
            f"C1={c494['by_stratum']['Class1_twins']['delta']:+.5f} "
            f"C2A={c494['by_stratum']['Class2A_coconut']['delta']:+.5f} "
            f"C2B={c494['by_stratum']['Class2B_unannot']['delta']:+.5f}"
        )

    return {
        "split": "dev_2_3",
        "sealed_confirm_locked": False,
        "casmi_files_read": 0,
        "m7_probes_weights": w5,
        "arms": arms,
        "seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-CU offline evaluation suite for MSAlign-timsTOF & Stage A.")
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--score-col", type=str, default="real")
    ap.add_argument("--p1-scores", type=Path, default=None)
    ap.add_argument("--p1-col", type=str, default="score")
    ap.add_argument("--p2-scores", type=Path, default=None)
    ap.add_argument("--p2-col", type=str, default="score")
    ap.add_argument("--train-mols", type=Path, required=True)
    ap.add_argument("--health-record", type=Path, default=None)
    ap.add_argument("--anacross-scores", type=Path, default=None)
    ap.add_argument("--population", choices=("sel", "conf", "both"), default="sel")
    ap.add_argument("--name", type=str, default="msalign_timstof")
    ap.add_argument("--skip-scorecard", action="store_true")
    ap.add_argument("--skip-dev04-oof", action="store_true")
    ap.add_argument("--skip-boardsim", action="store_true")
    ap.add_argument("--n-knockoffs", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out_report: dict[str, Any] = {
        "schema": "w18_c2a_msalign_eval/v1",
        "name": args.name,
        "scores_path": str(args.scores),
        "score_col": args.score_col,
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
    }

    if args.health_record is not None and args.health_record.is_file():
        rec = json.loads(args.health_record.read_text(encoding="utf-8"))
        fails = MH.check_record(rec)
        out_report["model_health"] = {"status": "PASS" if not fails else "FAIL", "failures": fails, "record": rec}
        _log(f"[model_health] {'PASS' if not fails else 'FAIL'} ({len(fails)} failures)")

    scores_df = pd.read_parquet(args.scores)
    p1_df = pd.read_parquet(args.p1_scores) if (args.p1_scores and args.p1_scores.is_file()) else None
    p2_df = pd.read_parquet(args.p2_scores) if (args.p2_scores and args.p2_scores.is_file()) else None
    ac_df = pd.read_parquet(args.anacross_scores) if (args.anacross_scores and args.anacross_scores.is_file()) else None

    pops = ("sel", "conf") if args.population == "both" else (args.population,)
    out_report["scorecards"] = {}
    if not args.skip_scorecard:
        for pop in pops:
            out_report["scorecards"][pop] = evaluate_scorecard_population(
                scores_df,
                p1_df,
                p2_df,
                args.train_mols,
                population=pop,
                score_col=args.score_col,
                blind_col="blind" if (args.score_col == "real" and "blind" in scores_df.columns) else None,
                stereo_col="stereo" if "stereo" in scores_df.columns else None,
                p1_col=args.p1_col,
                p2_col=args.p2_col,
                name=args.name,
                n_knockoffs=args.n_knockoffs,
                n_boot=args.n_boot,
            )

    if not args.skip_dev04_oof:
        out_report["dev04_oof_and_boardsim"] = run_nested_oof_dev04_and_boardsim(
            scores_df,
            score_col=args.score_col,
            anacross_df=ac_df,
            run_boardsim=not args.skip_boardsim,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_report, indent=2, sort_keys=True, default=float) + "\n")
    _log(f"Wrote offline eval report -> {args.out}")


if __name__ == "__main__":
    main()
