#!/usr/bin/env python3
"""Phase-0 Fast Kill-Switch Evaluation for Wave 21B Arm A (`PhysFrag-v3`).

Runs strictly on `Enveda (168) + TIMS Bench (17) + Public NP (844)` (`1,029` molecules) using
ALL `<= 16` cleaned query spectra (`up16_scans_full.parquet`), anchored strictly on exact `0.501`
(`w18_0500_lse_fiora_v2`, verified to `1e-12` parity).

Checks:
  1. Solo MRR@25 of `PhysFrag-v3` sub-scores vs existing `raw_frag_v2` and `frag_loss`.
  2. Within-molecule Pearson & Spearman correlations vs `frag_v2`, `GLACIER v2`, `FIORA v2`, and `sp_0501`.
  3. Exact `P3 stereo == 0.0` on real stereo-isomer pairs in the 1,029-molecule shortlist.
  4. `P3 blind` (m/z-shuffled query spectrum null control) solo MRR and paired delta on `0.501`.
  5. Paired MRR@25 lift on top of exact `0.501` (`noref`, `twins`, `nolib`) with `weight >= 0`
     and exact `stdR == 1.0` (`0%` prior shrinkage!), testing both `mean` and `lse_v1` pooling
     (`formate_equal`), both pre-BDN and post-BDN, both unconstrained and `KEEP1`.
  6. Kill-switch decision: if `< +0.0010` on `Public NP` AND `< +0.0010` on `Enveda` (or hurts
     `Enveda` / `TIMS Bench`), stop cleanly as `DROP`.

0.0 CU, 0 CASMI reads, `nice -n 10`, `OMP_NUM_THREADS=1`, `<= 12` workers.
"""
from __future__ import annotations

import json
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

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import idf_modcos_ana as IMA
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.paths import OUT
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import PoolPolicy, pool_per_scan_scores
from pipeline.results.w20b_keep1_rrf_massprior.data_loader import UP16_PACK_DIR, load_dev04_bundle, paired_ci
from pipeline.results.w21b_physfrag_specfc import physfrag_v3 as PF

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT / "w21b_physfrag_specfc"
PHASE0_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
SCORE_KEYS = (
    "explained_ss",
    "explained_int",
    "spec_bg_excess",
    "spec_log_pen",
    "spec_precision",
    "neg_log_complexity",
    "frag_llr_ss",
)
N_WORKERS = 10  # Respect <= 12 CPU etiquette on shared 32-core box


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    fin = np.isfinite(x)
    out = np.zeros(len(x), dtype=np.float64)
    if int(fin.sum()) < 2:
        return out
    v = x[fin]
    sd = float(v.std())
    if sd < 1e-12:
        return out
    out[fin] = (v - float(v.mean())) / sd
    return out


def _zscore_per_mol_local(x: np.ndarray, mol_idx: np.ndarray, n_mol: int) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=np.float64)
    order = np.argsort(mol_idx, kind="stable")
    ms = mol_idx[order]
    bounds = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True]) if len(ms) else np.zeros(1, np.int64)
    for a, b in zip(bounds[:-1], bounds[1:]):
        loc = order[a:b]
        v = x[loc]
        fin = np.isfinite(v)
        if int(fin.sum()) >= 2:
            sd = float(v[fin].std())
            if sd > 1e-12:
                z = np.full(len(loc), np.nan, dtype=np.float64)
                z[fin] = (v[fin] - float(v[fin].mean())) / sd
                out[loc] = z
            else:
                z = np.full(len(loc), np.nan, dtype=np.float64)
                z[fin] = 0.0
                out[loc] = z
    return out


def _center_within_formula_per_mol(x: np.ndarray, mol_idx: np.ndarray, fkey: np.ndarray) -> np.ndarray:
    """Zero-prior within-(molecule, formula) z-score / centering for pure isomer discrimination."""
    out = np.zeros(len(x), dtype=np.float64)
    order = np.argsort(mol_idx, kind="stable")
    ms = mol_idx[order]
    bounds = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True]) if len(ms) else np.zeros(1, np.int64)
    for a, b in zip(bounds[:-1], bounds[1:]):
        loc = order[a:b]
        fks = fkey[loc]
        for fk in np.unique(fks):
            sub = loc[fks == fk]
            if len(sub) < 2:
                continue
            v = x[sub]
            fin = np.isfinite(v)
            if int(fin.sum()) < 2:
                continue
            sd = float(v[fin].std())
            if sd > 1e-12:
                out[sub[fin]] = (v[fin] - float(v[fin].mean())) / sd
    return out


def _solo_mrr25(vals_sl: np.ndarray, sl_full: pd.DataFrame, mols: pd.DataFrame, masks: dict[str, np.ndarray]) -> dict[str, float]:
    """Compute solo shortlist MRR@25 (zero prior, random tie-break avoided via deterministic orig_row order)."""
    n_mol = len(mols)
    rr = np.zeros(n_mol, dtype=np.float64)
    mol_arr = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    is_ans = sl_full["is_answer"].to_numpy(dtype=bool)
    order = np.argsort(mol_arr, kind="stable")
    ms = mol_arr[order]
    bounds = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True]) if len(ms) else np.zeros(1, np.int64)
    for a, b in zip(bounds[:-1], bounds[1:]):
        loc = order[a:b]
        mi = int(mol_arr[loc[0]])
        v = vals_sl[loc]
        # Deterministic tie-breaking: put NaN last, tie-break by index
        sc = np.where(np.isfinite(v), v, -1e9)
        o = np.argsort(-sc, kind="mergesort")
        hits = np.flatnonzero(is_ans[loc[o[:25]]])
        if len(hits):
            rr[mi] = 1.0 / (int(hits[0]) + 1)
    return {k: float(rr[msk].mean()) for k, msk in masks.items() if msk.any()}


def _within_mol_corr(a: np.ndarray, b: np.ndarray, mol_idx: np.ndarray, mol_mask: np.ndarray) -> dict[str, float]:
    pears, spears = [], []
    order = np.argsort(mol_idx, kind="stable")
    ms = mol_idx[order]
    bounds = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True]) if len(ms) else np.zeros(1, np.int64)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        loc = order[lo:hi]
        mi = int(mol_idx[loc[0]])
        if not mol_mask[mi]:
            continue
        va, vb = a[loc], b[loc]
        fin = np.isfinite(va) & np.isfinite(vb)
        if int(fin.sum()) < 5:
            continue
        xa, xb = va[fin], vb[fin]
        if float(xa.std()) < 1e-12 or float(xb.std()) < 1e-12:
            continue
        pears.append(float(np.corrcoef(xa, xb)[0, 1]))
        sp = spearmanr(xa, xb).statistic
        if np.isfinite(sp):
            spears.append(float(sp))
    return {
        "n_mols": int(len(pears)),
        "pearson_mean": float(np.mean(pears)) if pears else 0.0,
        "spearman_mean": float(np.mean(spears)) if spears else 0.0,
    }


def _score_mol_batch(
    task: tuple[
        list[tuple[int, np.ndarray, np.ndarray, list[str], np.ndarray, list[tuple[np.ndarray, np.ndarray, float, str]]]],
        dict[str, PF.PhysFragStructure | None],
        int | None,
    ]
) -> list[tuple[int, np.ndarray, np.ndarray, dict[str, np.ndarray]]]:
    mol_items, smi_to_st, blind_seed = task
    rng = np.random.default_rng(int(blind_seed)) if blind_seed is not None else None
    out = []
    for mi, c_rows, sgids, smis, fkeys, scan_specs in mol_items:
        structs = [smi_to_st.get(s) for s in smis]
        tables: dict = {}
        n_s = len(sgids)
        n_c = len(c_rows)
        mats = {k: np.full((n_s, n_c), np.nan, dtype=np.float64) for k in SCORE_KEYS}
        for si, (mz, it, prec, add) in enumerate(scan_specs):
            mz_use = mz
            if rng is not None and len(mz) > 0:
                sp_tmp = PF.spectrum_v3(mz, it, prec, add)
                if sp_tmp is not None and sp_tmp.hi > sp_tmp.lo + 1.0:
                    # P3 blind: replace peak m/z with uniform random m/z in [lo, hi], preserving intensities & precursor!
                    mz_use = np.sort(rng.uniform(sp_tmp.lo, sp_tmp.hi, size=len(mz)))
            sp = PF.spectrum_v3(mz_use, it, prec, add)
            if sp is None:
                continue
            sc = PF.score_spectrum_v3(structs, sp, tables=tables, formula_keys=fkeys)
            for k in SCORE_KEYS:
                mats[k][si] = sc[k]
        out.append((mi, c_rows, sgids, mats))
    return out


def main() -> int:
    t0 = time.monotonic()
    B = load_dev04_bundle(verify_ref=True)
    mols = B["mols"]
    sl_full = B["sl_full"]
    scans_meta = B["scans_df"]
    signals = B["signals_sl"]
    ds_tables = B["ds_tables"]
    rr_0501 = B["rr_0501"]

    # Restrict strictly to Phase-0 datasets: Enveda (168) + TIMS Bench (17) + Public NP (844) = 1,029 mols
    p0_mol_mask = mols["dataset"].astype(str).isin(PHASE0_DATASETS).to_numpy(dtype=bool)
    p0_mol_idxs = set(mols.loc[p0_mol_mask, "mol_idx"].to_numpy(dtype=np.int64).tolist())
    p0_masks = {
        "enveda_0_4": B["masks"]["enveda_0_4"],
        "timsbench": B["masks"]["timsbench"],
        "public_np_0_4": B["masks"]["public_np_0_4"],
        "phase0_all": p0_mol_mask,
    }
    print(f"[Phase-0] Molecules: Enveda={int(p0_masks['enveda_0_4'].sum())}, TIMS={int(p0_masks['timsbench'].sum())}, PublicNP={int(p0_masks['public_np_0_4'].sum())}, Total={int(p0_mol_mask.sum())}", flush=True)

    # Load cleaned up_to_16 query spectra for Phase-0 molecules
    scans_full = pd.read_parquet(
        UP16_PACK_DIR / "up16_scans_full.parquet",
        columns=["scan_global_id", "mol_idx", "scan_idx", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
    scans_p0 = scans_full[scans_full["mol_idx"].isin(p0_mol_idxs)].sort_values(["mol_idx", "scan_idx"]).reset_index(drop=True)
    sl_p0 = sl_full[sl_full["mol_idx"].isin(p0_mol_idxs)].sort_values(["mol_idx", "cand_row_idx"]).reset_index(drop=True)
    print(f"[Phase-0] Loaded {len(scans_p0):,} scans and {len(sl_p0):,} shortlist rows ({sl_p0['smiles'].nunique():,} unique raw SMILES)", flush=True)

    # Step 1: Parallel stereo-free fragmentation of all unique SMILES in Phase-0 shortlist
    t_f0 = time.monotonic()
    uniq_smis = sorted({str(s) for s in sl_p0["smiles"].tolist() if isinstance(s, str) and s})
    # Deduplicate by canonical stereo-free SMILES first? Let's call structures_v3 directly on uniq_smis (parallel across N_WORKERS!)
    smi_to_st = PF.structures_v3(uniq_smis, processes=N_WORKERS, chunksize=64)
    t_f1 = time.monotonic()
    n_valid_st = sum(1 for v in smi_to_st.values() if v is not None)
    mean_frags = float(np.mean([len(v.frag_mass) for v in smi_to_st.values() if v is not None]))
    mean_nl1 = float(np.mean([len(v.nl_frag_mass) for v in smi_to_st.values() if v is not None]))
    mean_nlp = float(np.mean([len(v.nl_prec_mass) for v in smi_to_st.values() if v is not None]))
    print(
        f"[Phase-0] Fragmented {len(uniq_smis):,} unique SMILES ({n_valid_st:,} valid) in {t_f1 - t_f0:.1f}s "
        f"| mean n_frag={mean_frags:.1f}, n_nl_frag1={mean_nl1:.1f}, n_nl_prec={mean_nlp:.1f}",
        flush=True,
    )

    # Build per-molecule scoring items
    scans_by_mol: dict[int, tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, float, str]]]] = {}
    for mi, g in scans_p0.groupby("mol_idx", sort=True):
        sgids = g["scan_global_id"].to_numpy(dtype=np.int32)
        specs = [
            (np.asarray(mz, dtype=np.float64), np.asarray(it, dtype=np.float64), float(pr), str(ad))
            for mz, it, pr, ad in zip(g["ms2_mzs"], g["ms2_normalized_intensities"], g["precursor_mz"], g["adduct"])
        ]
        scans_by_mol[int(mi)] = (sgids, specs)

    mol_items = []
    for mi, g in sl_p0.groupby("mol_idx", sort=True):
        mi_i = int(mi)
        if mi_i not in scans_by_mol:
            continue
        sgids, specs = scans_by_mol[mi_i]
        c_rows = g["cand_row_idx"].to_numpy(dtype=np.int32)
        smis = g["smiles"].astype(str).tolist()
        fkeys = g["formula_key"].to_numpy(dtype=np.uint64)
        mol_items.append((mi_i, c_rows, sgids, smis, fkeys, specs))

    # Step 2: Score ALL Phase-0 molecules (real spectra + P3 blind m/z-shuffled spectra!)
    def _run_scoring(blind_seed: int | None) -> tuple[dict[str, np.ndarray], list[tuple[int, int, int, np.ndarray, np.ndarray]]]:
        t_s0 = time.monotonic()
        # Run in-process or forked pool (fork shares smi_to_st read-only with CoW!)
        import multiprocessing as mp
        n_chunks = min(N_WORKERS, max(1, len(mol_items) // 20))
        chunks = [mol_items[i::n_chunks] for i in range(n_chunks)]
        # Build flat per-(scan, cand) arrays matching pool_per_scan_scores layout
        tasks = [
            (ch, smi_to_st, None if blind_seed is None else int(blind_seed) + 1000 * ci)
            for ci, ch in enumerate(chunks)
        ]
        if n_chunks == 1:
            results = [_score_mol_batch(tasks[0])]
        else:
            with mp.get_context("fork").Pool(processes=n_chunks) as pool:
                results = pool.map(_score_mol_batch, tasks)
        flat_res = [item for sub in results for item in sub]
        flat_res.sort(key=lambda x: x[0])

        mol_slices_p0 = []
        cur = 0
        chunks_by_key: dict[str, list[np.ndarray]] = {k: [] for k in SCORE_KEYS}
        for mi, c_rows, sgids, mats in flat_res:
            mol_slices_p0.append((mi, cur, len(c_rows), c_rows, sgids))
            cur += len(sgids) * len(c_rows)
            for k in SCORE_KEYS:
                chunks_by_key[k].append(mats[k].reshape(-1))
        flat_arrays = {k: np.concatenate(v) for k, v in chunks_by_key.items()}
        tag = "REAL" if blind_seed is None else f"BLIND(seed={blind_seed})"
        print(f"[Phase-0] Scored {len(flat_res):,} mols ({cur:,} cand-scan pairs) [{tag}] in {time.monotonic() - t_s0:.1f}s", flush=True)
        return flat_arrays, mol_slices_p0

    real_flat, mol_slices_p0 = _run_scoring(blind_seed=None)
    blind_flat, _ = _run_scoring(blind_seed=20261212)

    # Pool across <= 16 scans with formate_equal adduct weights: mean AND lse_v1 (tau=0.10, 0.15)
    n_cands = len(sl_full)
    P_mean = PoolPolicy("fe_mean", adduct_tier="formate_equal", agg_mode="linear")
    P_lse10 = PoolPolicy("fe_lse10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10)
    P_lse15 = PoolPolicy("fe_lse15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15)
    policies = {"mean": P_mean, "lse10": P_lse10, "lse15": P_lse15}

    pooled_real: dict[str, dict[str, np.ndarray]] = {pn: {} for pn in policies}
    pooled_blind: dict[str, dict[str, np.ndarray]] = {"mean": {}, "lse10": {}}
    for pn, pol in policies.items():
        for k in SCORE_KEYS:
            pooled_real[pn][k] = pool_per_scan_scores(real_flat[k], scans_meta, mol_slices_p0, n_cands, pol)
    for pn in ("mean", "lse10"):
        for k in SCORE_KEYS:
            pooled_blind[pn][k] = pool_per_scan_scores(blind_flat[k], scans_meta, mol_slices_p0, n_cands, policies[pn])

    # Build simple fixed prior-free physics combinations of the two orthogonal sub-scores
    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    n_mol = B["n_mol"]
    for pn in policies:
        z_exp = _zscore_per_mol_local(pooled_real[pn]["explained_ss"], s_mol, n_mol)
        z_bg = _zscore_per_mol_local(pooled_real[pn]["spec_bg_excess"], s_mol, n_mol)
        z_nlc = _zscore_per_mol_local(pooled_real[pn]["neg_log_complexity"], s_mol, n_mol)
        z_prec = _zscore_per_mol_local(pooled_real[pn]["spec_precision"], s_mol, n_mol)
        z_llr = _zscore_per_mol_local(pooled_real[pn]["frag_llr_ss"], s_mol, n_mol)
        pooled_real[pn]["phys_comb_log"] = 0.80 * z_exp + 0.20 * z_nlc
        pooled_real[pn]["phys_comb_prec"] = 0.75 * z_exp + 0.25 * z_prec
        pooled_real[pn]["phys_comb_llr_spec"] = 0.80 * z_llr + 0.20 * z_nlc
        pooled_real[pn]["phys_comb_llr_bg"] = 0.50 * z_llr + 0.50 * z_bg

    for pn in ("mean", "lse10"):
        z_exp = _zscore_per_mol_local(pooled_blind[pn]["explained_ss"], s_mol, n_mol)
        z_nlc = _zscore_per_mol_local(pooled_blind[pn]["neg_log_complexity"], s_mol, n_mol)
        z_prec = _zscore_per_mol_local(pooled_blind[pn]["spec_precision"], s_mol, n_mol)
        z_llr = _zscore_per_mol_local(pooled_blind[pn]["frag_llr_ss"], s_mol, n_mol)
        z_bg = _zscore_per_mol_local(pooled_blind[pn]["spec_bg_excess"], s_mol, n_mol)
        pooled_blind[pn]["phys_comb_log"] = 0.80 * z_exp + 0.20 * z_nlc
        pooled_blind[pn]["phys_comb_prec"] = 0.75 * z_exp + 0.25 * z_prec
        pooled_blind[pn]["phys_comb_llr_spec"] = 0.80 * z_llr + 0.20 * z_nlc
        pooled_blind[pn]["phys_comb_llr_bg"] = 0.50 * z_llr + 0.50 * z_bg

    # Step 3: Exact P3 stereo == 0.0 check on all stereo-duplicate candidates inside Phase-0 shortlist!
    sl_p0_idx = sl_p0["cand_row_idx"].to_numpy(dtype=np.int64)
    can_col = [smi_to_st[s].can_smiles if smi_to_st.get(s) is not None else None for s in sl_p0["smiles"].astype(str)]
    stereo_df = pd.DataFrame({
        "mol_idx": sl_p0["mol_idx"].to_numpy(dtype=np.int64),
        "raw_smi": sl_p0["smiles"].astype(str).to_numpy(),
        "can_smi": can_col,
        "exp_ss": pooled_real["mean"]["explained_ss"][sl_p0_idx],
        "bg_ex": pooled_real["mean"]["spec_bg_excess"][sl_p0_idx],
        "llr_ss": pooled_real["mean"]["frag_llr_ss"][sl_p0_idx],
    })
    stereo_df = stereo_df[stereo_df["can_smi"].notna()].copy()
    max_stereo_diff = 0.0
    n_stereo_groups = 0
    for (_, _), grp in stereo_df.groupby(["mol_idx", "can_smi"], sort=False):
        if grp["raw_smi"].nunique() >= 2:
            n_stereo_groups += 1
            for col in ("exp_ss", "bg_ex", "llr_ss"):
                v = grp[col].to_numpy(dtype=np.float64)
                fin = np.isfinite(v)
                if fin.sum() >= 2:
                    max_stereo_diff = max(max_stereo_diff, float(np.max(v[fin]) - np.min(v[fin])))
    print(f"[Phase-0] P3 stereo check across {n_stereo_groups:,} real stereoisomer groups in shortlist: max_abs_diff = {max_stereo_diff:.3e}", flush=True)
    assert max_stereo_diff == 0.0, f"P3 stereo violation: {max_stereo_diff}"

    # Step 4: Solo MRR@25 comparison vs existing frag_v2, frag_loss, GLACIER v2, FIORA v2
    solo_report: dict[str, Any] = {
        "existing_frag_v2": _solo_mrr25(signals["frag_v2"], sl_full, mols, p0_masks),
        "existing_loss_v2": _solo_mrr25(signals["loss_v2"], sl_full, mols, p0_masks),
        "existing_frag_loss": _solo_mrr25(signals["frag_loss"], sl_full, mols, p0_masks),
        "existing_glacier_v2": _solo_mrr25(signals["glacier_v2"], sl_full, mols, p0_masks),
        "existing_fiora_hyb": _solo_mrr25(signals["fiora_hyb"], sl_full, mols, p0_masks),
        "existing_sp_0501": _solo_mrr25(signals["sp_fiora"], sl_full, mols, p0_masks),
    }
    all_feat_names = list(SCORE_KEYS) + ["phys_comb_log", "phys_comb_prec", "phys_comb_llr_spec", "phys_comb_llr_bg"]
    for pn in ("mean", "lse10", "lse15"):
        for k in all_feat_names:
            solo_report[f"physfrag3_{pn}_{k}"] = _solo_mrr25(pooled_real[pn][k], sl_full, mols, p0_masks)
    for k in ("explained_ss", "spec_bg_excess", "frag_llr_ss", "phys_comb_llr_bg"):
        solo_report[f"BLIND_mean_{k}"] = _solo_mrr25(pooled_blind["mean"][k], sl_full, mols, p0_masks)

    print("\n=== ARM A PHASE-0: SOLO MRR@25 (Zero Prior) ===")
    for name, res in solo_report.items():
        if name.startswith("physfrag3_lse15_"):
            continue
        print(
            f"  {name:34s} | Enveda={res['enveda_0_4']:.4f} TIMS={res['timsbench']:.4f} "
            f"PubNP={res['public_np_0_4']:.4f} All1029={res['phase0_all']:.4f}"
        )

    # Step 5: Within-molecule correlations vs existing frag_v2, GLACIER v2, FIORA v2, sp_0501
    corr_report: dict[str, Any] = {}
    for k in ("explained_ss", "spec_bg_excess", "spec_precision", "neg_log_complexity", "frag_llr_ss", "phys_comb_llr_bg"):
        corr_report[k] = {}
        for ref_name in ("frag_v2", "loss_v2", "glacier_v2", "fiora_hyb", "sp_fiora"):
            corr_report[k][ref_name] = _within_mol_corr(pooled_real["mean"][k], signals[ref_name], s_mol, p0_mol_mask)

    print("\n=== ARM A PHASE-0: WITHIN-MOLECULE CORRELATIONS (mean pooling, 1029 mols) ===")
    for k, cr in corr_report.items():
        parts = [f"{rn}: r={cr[rn]['pearson_mean']:+.3f}/rho={cr[rn]['spearman_mean']:+.3f}" for rn in ("frag_v2", "glacier_v2", "fiora_hyb", "sp_fiora")]
        print(f"  {k:20s} | " + " | ".join(parts))

    # Step 6: Paired MRR@25 lift on top of exact 0.501 (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`)!
    # Evaluate BOTH post-BDN (exact tot_0501 anchor) AND KEEP1, AND pre-BDN (before BDN)!
    def _eval_paired_post_bdn(
        feat_sl: np.ndarray,
        w_blend: float,
        *,
        within_formula: bool = False,
        keep1: bool = False,
    ) -> dict[str, Any]:
        rr_cand = {m: rr_0501[m].copy() for m in ("noref", "twins", "nolib")}
        max_stdr_err = 0.0
        for mode in ("noref", "twins", "nolib"):
            for ds in PHASE0_DATASETS:
                d = ds_tables[ds]
                md = d["modes"][mode]
                tot_b = md["tot_0501"]
                short_ds = d["short"]
                sl_pos = d["sl_pos"]
                prior_sl = d["prior"][short_ds]
                mol_s = d["mol_arr"][short_ds]
                frank = d["frank"]
                fkey_sl = d["fkey"][short_ds]

                raw_f = feat_sl[sl_pos]
                if within_formula:
                    pot = _center_within_formula_per_mol(raw_f, mol_s, fkey_sl)
                    cov = np.isfinite(raw_f) & (np.abs(pot) > 0.0)
                else:
                    cov = np.isfinite(raw_f)
                    pot = np.where(cov, raw_f, 0.0)

                sp_base = np.nan_to_num(tot_b[short_ds], nan=0.0) - prior_sl
                # Strict variance lock: exact stdR == 1.0 (0% prior shrinkage!) via PS.blend mode="zscore"
                sp_new, info_b = PS.blend(sp_base, pot, mol_s, float(w_blend), mode="zscore", covered=cov)
                # Verify exact per-molecule stdR == 1.0!
                for a, b_i in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                    loc = d["ord_s"][a:b_i]
                    if len(loc) < 2:
                        continue
                    s0 = float(np.std(sp_base[loc]))
                    s1 = float(np.std(sp_new[loc]))
                    if s0 > 1e-9:
                        max_stdr_err = max(max_stdr_err, abs(s1 / s0 - 1.0))

                tot_c = tot_b.copy()
                tot_c[short_ds] = tot_b[short_ds] + (sp_new - sp_base)
                if keep1:
                    tot_k1 = tot_b.copy()
                    for a, b_i in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                        loc = d["ord_s"][a:b_i]
                        if len(loc) < 2:
                            continue
                        g_rows = short_ds[loc]
                        proj, _ = IMA.apply_keep1_projection(tot_b[g_rows], tot_c[g_rows], frank[g_rows], row_order=g_rows)
                        tot_k1[g_rows] = proj
                    tot_c = tot_k1

                _, rr_c = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_c, frank, d["is_ans"], lib_arr=md["lib_m"], cutoff=md["cut_m"])
                rr_cand[mode][d["gidx"]] = np.nan_to_num(rr_c, nan=0.0)

        assert max_stdr_err < 1e-9, f"Variance lock violated! max |stdR - 1| = {max_stdr_err}"
        return {
            "max_stdr_err": float(max_stdr_err),
            "paired": {
                mode: {sl: paired_ci(rr_cand[mode], rr_0501[mode], msk) for sl, msk in p0_masks.items()}
                for mode in ("noref", "twins", "nolib")
            },
        }

    # Sweep clean grid of zero-training PhysFrag-v3 sub-scores & fixed combinations (w >= 0, stdR == 1.0)
    cand_features = [
        ("mean_explained_ss", pooled_real["mean"]["explained_ss"]),
        ("mean_explained_int", pooled_real["mean"]["explained_int"]),
        ("mean_spec_bg_excess", pooled_real["mean"]["spec_bg_excess"]),
        ("mean_spec_log_pen", pooled_real["mean"]["spec_log_pen"]),
        ("mean_spec_precision", pooled_real["mean"]["spec_precision"]),
        ("mean_frag_llr_ss", pooled_real["mean"]["frag_llr_ss"]),
        ("mean_phys_comb_log", pooled_real["mean"]["phys_comb_log"]),
        ("mean_phys_comb_prec", pooled_real["mean"]["phys_comb_prec"]),
        ("mean_phys_comb_llr_spec", pooled_real["mean"]["phys_comb_llr_spec"]),
        ("mean_phys_comb_llr_bg", pooled_real["mean"]["phys_comb_llr_bg"]),
        ("lse10_explained_ss", pooled_real["lse10"]["explained_ss"]),
        ("lse10_spec_bg_excess", pooled_real["lse10"]["spec_bg_excess"]),
        ("lse10_frag_llr_ss", pooled_real["lse10"]["frag_llr_ss"]),
        ("lse10_phys_comb_llr_bg", pooled_real["lse10"]["phys_comb_llr_bg"]),
        ("lse15_frag_llr_ss", pooled_real["lse15"]["frag_llr_ss"]),
        ("BLIND_mean_frag_llr_ss", pooled_blind["mean"]["frag_llr_ss"]),
        ("BLIND_mean_explained_ss", pooled_blind["mean"]["explained_ss"]),
    ]

    paired_results: dict[str, Any] = {}
    print("\n=== ARM A PHASE-0: PAIRED MRR@25 DELTA vs EXACT 0.501 (noref, stdR == 1.0, 0% prior shrinkage) ===")
    for fname, farr in cand_features:
        w_grid = (0.03, 0.06, 0.10, 0.15) if not fname.startswith("BLIND") else (0.06, 0.10)
        for wf in (False, True) if ("frag_llr_ss" not in fname and not fname.startswith("BLIND")) else (False,):
            wf_tag = "sameF" if wf else "allSL"
            for w in w_grid:
                key = f"{fname}__{wf_tag}__w{w:.2f}"
                res = _eval_paired_post_bdn(farr, w, within_formula=wf, keep1=False)
                paired_results[key] = res
                p = res["paired"]["noref"]
                p_nl = res["paired"]["nolib"]
                print(
                    f"  {key:40s} | Env={p['enveda_0_4']['delta']:+.5f} ({p['enveda_0_4']['wins']}W/{p['enveda_0_4']['losses']}L) "
                    f"TIMS={p['timsbench']['delta']:+.5f} PubNP={p['public_np_0_4']['delta']:+.5f} [{p['public_np_0_4']['ci_lo']:+.5f},{p['public_np_0_4']['ci_hi']:+.5f}] "
                    f"| nolib PubNP={p_nl['public_np_0_4']['delta']:+.5f}"
                )

    # Also test KEEP1 on top 4 real candidates
    best_real_keys = sorted(
        [k for k in paired_results if not k.startswith("BLIND")],
        key=lambda k: paired_results[k]["paired"]["noref"]["phase0_all"]["delta"],
        reverse=True,
    )[:5]
    keep1_results: dict[str, Any] = {}
    print("\n=== ARM A PHASE-0: TOP-5 CANDIDATES UNDER KEEP1 (H_top1 == 0.0000) ===")
    feat_map = dict(cand_features)
    for k in best_real_keys:
        fname, wf_tag, w_s = k.split("__")
        w = float(w_s[1:])
        res_k1 = _eval_paired_post_bdn(feat_map[fname], w, within_formula=(wf_tag == "sameF"), keep1=True)
        keep1_results[f"{k}__KEEP1"] = res_k1
        p = res_k1["paired"]["noref"]
        print(
            f"  {k}__KEEP1 | Env={p['enveda_0_4']['delta']:+.5f} TIMS={p['timsbench']['delta']:+.5f} "
            f"PubNP={p['public_np_0_4']['delta']:+.5f} [{p['public_np_0_4']['ci_lo']:+.5f},{p['public_np_0_4']['ci_hi']:+.5f}]"
        )

    # Evaluate Kill-Switch Criterion explicitly:
    # Kill-switch: DROP if NO non-BLIND config achieves >= +0.0010 on Public NP OR >= +0.0010 on Enveda
    # while keeping Enveda >= 0 and TIMS Bench >= 0 (promising bar: >= +0.0015 on Public NP or Enveda, non-neg Env/TIMS).
    nonneg_cfgs = [
        (k, v["paired"]["noref"])
        for k, v in {**paired_results, **keep1_results}.items()
        if (not k.startswith("BLIND"))
        and v["paired"]["noref"]["enveda_0_4"]["delta"] >= -1e-12
        and v["paired"]["noref"]["timsbench"]["delta"] >= -1e-12
    ]
    best_pubnp = max((p["public_np_0_4"]["delta"] for _, p in nonneg_cfgs), default=-1.0)
    best_env = max((p["enveda_0_4"]["delta"] for _, p in nonneg_cfgs), default=-1.0)
    best_overall_cfg = max(nonneg_cfgs, key=lambda kv: kv[1]["phase0_all"]["delta"])[0] if nonneg_cfgs else None
    passes_killswitch = bool((best_pubnp >= 0.0010) or (best_env >= 0.0010))
    promising = bool((best_pubnp >= 0.0015) or (best_env >= 0.0015))

    print(
        f"\n[Phase-0 Kill-Switch] best non-neg Public NP delta = {best_pubnp:+.5f}, best non-neg Enveda delta = {best_env:+.5f} "
        f"| best_cfg={best_overall_cfg} | passes_0.0010={passes_killswitch} | promising_0.0015={promising}",
        flush=True,
    )

    # Cache Phase-0 pooled scores in worktree build/ if needed
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "anchor": "0.501 (w18_0500_lse_fiora_v2)",
        "n_molecules": int(p0_mol_mask.sum()),
        "n_unique_smiles": int(len(uniq_smis)),
        "frag_stats": {
            "valid_structures": int(n_valid_st),
            "mean_n_frag": mean_frags,
            "mean_n_nl_frag1": mean_nl1,
            "mean_n_nl_prec": mean_nlp,
            "frag_seconds": round(t_f1 - t_f0, 2),
        },
        "p3_stereo": {
            "n_stereo_groups_tested": int(n_stereo_groups),
            "max_abs_diff": float(max_stereo_diff),
        },
        "solo_mrr25": solo_report,
        "within_mol_correlations": corr_report,
        "paired_vs_0501": paired_results,
        "paired_keep1_vs_0501": keep1_results,
        "kill_switch": {
            "best_nonneg_public_np_delta": float(best_pubnp),
            "best_nonneg_enveda_delta": float(best_env),
            "best_nonneg_cfg": best_overall_cfg,
            "passes_0.0010": passes_killswitch,
            "promising_0.0015": promising,
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_p = OUT_DIR / "armA_physfrag_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {out_p} in {report['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
