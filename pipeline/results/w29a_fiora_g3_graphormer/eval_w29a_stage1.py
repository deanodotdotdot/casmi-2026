#!/usr/bin/env python3
"""100% leak-free Stage-1 evaluation for Wave 29A (`FIORA-Graphormer v3`).

Evaluates a Stage-1 trained `FIORA-Graphormer v3` checkpoint strictly on 100% leak-free
cohorts (`0` `IK14` overlap with ALL FIVE cohorts verified in `pack/manifest.json`, `0` CASMI
reads, `0` `sealed_1_3` reads, `0` `final_slice_t1.txt` overlap):
  1. Standalone MRR@25 (`fg3_u16_hybrid`, `fg3_u16_entropy`, `fg3_u16_cosine`, `fg3_u3_hybrid`)
     on `Enveda 168`, `TIMS Bench 17`, `Public NP`, and `GNPS` (plus `pos_only`, `neg_only`,
     `has_na_k` slices) and zero-shot `MetaSci 104` spectral physics.
  2. Genuine Architectural Orthogonality: per-molecule Spearman correlation (all-shortlist &
     same-formula) against BOTH `GLACIER v2` AND `FIORA v2 (w18b)`.
  3. Additive Full-Stack Integration into BOTH `0.501` (`base_0501`, NO `w22b`!) AND `w22b`
     (`a4b_dem_b2_s25_t95`) inside `combiner_v2`'s forward slot at strict `stdR == 1.0`,
     `0%` prior shrinkage, `weight >= 0`, with nested 5-fold OOF weight selection across all
     4 `dev04` datasets (`noref`, `twins`, `nolib`), testing BOTH:
       - `replace_fiora`: `GLACIER v2 + FIORA-G3` (`w_fiora = 0`, replacing `FIORA v2`)
       - `three_way_add`: `GLACIER v2 + FIORA v2 + FIORA-G3` (3-way forward slot)
  4. `S0-2` Exposure Check (`exposure_did_vs_flare_v2`) across `dev04` (asserting `0` overlap
     between ALL `dev04` answers and Stage-1 train), `pipeline/model_health.py` audit,
     `P3 blind/stereo == 0.0`, and `200`-row GPU-vs-CPU parity verification.
"""
from __future__ import annotations

import argparse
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.orth_anacross import score_s_sel as SS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w22b_lib_promotion_guard.judge_lib_guard_hook import (  # noqa: E402
    apply_promotion_guard_to_hook_outputs,
)
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

DEFAULT_UP16_PACK = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
DEFAULT_UP16_SCORED = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
DEFAULT_W18B_SCORES = Path(
    "/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet"
)
DEFAULT_PACK_DIR = Path("/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/pack")

# Weight grids (strictly >= 0, sum <= 1)
REPLACE_WEIGHT_GRID: tuple[float, ...] = (0.0, 0.08, 0.14, 0.20, 0.26, 0.32)
THREE_WAY_GRID: tuple[tuple[float, float], ...] = (
    (0.14, 0.00),  # baseline 0.501 (GLACIER + 0.14 FIORA v2)
    (0.14, 0.06),
    (0.14, 0.10),
    (0.14, 0.14),
    (0.14, 0.18),
    (0.10, 0.14),
    (0.07, 0.14),
    (0.07, 0.21),
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def blend_three_forward_into_glacier_slot(
    glacier_scores: np.ndarray,
    fiora_scores: np.ndarray | None,
    fg3_scores: np.ndarray | None,
    s_mol: np.ndarray,
    n_mol: int,
    *,
    w_fiora: float = 0.14,
    w_fg3: float = 0.0,
    fill_na_k: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Variance-preserving (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`) 2-way/3-way forward-slot blend.

    When GLACIER v2 is finite (`sd_g > 1e-12`):
      `comb = w_g * z(GLACIER) + w_f * z(FIORA_v2) + w_3 * z(FIORA_G3)` (with `w_g = 1 - w_f - w_3 >= 0`)
      rescaled to the EXACT original `(mean_g, sd_g)` of GLACIER v2 (`stdR == 1.0`, zero shrinkage).
    When GLACIER v2 is absent (`< 2` finite scores, e.g. `[M+Na]+`/`[M+K]+`) and `fill_na_k=True`:
      backfills using `FIORA_v2` / `FIORA_G3` (preserving exact FIORA scale when both are active).
    """
    w_f = float(w_fiora)
    w_3 = float(w_fg3)
    if w_f < 0.0 or w_3 < 0.0 or (w_f + w_3) > 1.0 + 1e-9:
        raise ValueError(f"Invalid forward weights: w_fiora={w_f}, w_fg3={w_3}")
    out = np.asarray(glacier_scores, dtype=np.float64).copy()
    stats: dict[str, Any] = {"n_blended": 0, "n_backfilled": 0, "n_skipped": 0, "max_std_err": 0.0, "max_mean_err": 0.0}
    if (w_f <= 0.0 or fiora_scores is None) and (w_3 <= 0.0 or fg3_scores is None):
        return out, stats

    fi = None if fiora_scores is None else np.asarray(fiora_scores, dtype=np.float64)
    f3 = None if fg3_scores is None else np.asarray(fg3_scores, dtype=np.float64)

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
        g_fin = np.isfinite(gv)
        has_g = (g_fin.sum() >= 2) and (float(np.nanstd(gv)) > 1e-12)

        fv = None if fi is None else fi[rows]
        f_fin = None if fv is None else np.isfinite(fv)
        has_f = (fv is not None) and (w_f > 0.0) and (f_fin.sum() >= 2) and (float(np.nanstd(fv)) > 1e-12)

        v3 = None if f3 is None else f3[rows]
        m3_fin = None if v3 is None else np.isfinite(v3)
        has_3 = (v3 is not None) and (w_3 > 0.0) and (m3_fin.sum() >= 2) and (float(np.nanstd(v3)) > 1e-12)

        if has_g:
            if not has_f and not has_3:
                stats["n_skipped"] += 1
                continue
            mu_g = float(np.nanmean(gv))
            sd_g = float(np.nanstd(gv))
            g_fill = np.where(g_fin, gv, float(np.nanmin(gv[g_fin])))
            zg = _zscore_1d(g_fill)

            wf_eff = w_f if has_f else 0.0
            w3_eff = w_3 if has_3 else 0.0
            wg_eff = max(0.0, 1.0 - wf_eff - w3_eff)
            comb = wg_eff * zg
            if has_f and fv is not None and f_fin is not None:
                f_fill = np.where(f_fin, fv, float(np.nanmin(fv[f_fin])))
                comb = comb + wf_eff * _zscore_1d(f_fill)
            if has_3 and v3 is not None and m3_fin is not None:
                v3_fill = np.where(m3_fin, v3, float(np.nanmin(v3[m3_fin])))
                comb = comb + w3_eff * _zscore_1d(v3_fill)

            sd_c = float(np.std(comb))
            if sd_c > 1e-12:
                new_v = mu_g + (comb - float(np.mean(comb))) * (sd_g / sd_c)
                out[rows] = new_v
                stats["n_blended"] += 1
                stats["max_std_err"] = max(stats["max_std_err"], abs(float(np.std(new_v)) - sd_g))
                stats["max_mean_err"] = max(stats["max_mean_err"], abs(float(np.mean(new_v)) - mu_g))
            else:
                stats["n_skipped"] += 1
        elif fill_na_k and (has_f or has_3):
            if has_f and has_3 and fv is not None and v3 is not None and f_fin is not None and m3_fin is not None:
                mu_f = float(np.nanmean(fv))
                sd_f = float(np.nanstd(fv))
                f_fill = np.where(f_fin, fv, float(np.nanmin(fv[f_fin])))
                v3_fill = np.where(m3_fin, v3, float(np.nanmin(v3[m3_fin])))
                tot_w = w_f + w_3
                comb = (w_f / tot_w) * _zscore_1d(f_fill) + (w_3 / tot_w) * _zscore_1d(v3_fill)
                sd_c = float(np.std(comb))
                if sd_c > 1e-12:
                    out[rows] = mu_f + (comb - float(np.mean(comb))) * (sd_f / sd_c)
                else:
                    out[rows] = np.where(f_fin, fv, np.nan)
            elif has_f and fv is not None and f_fin is not None:
                out[rows] = np.where(f_fin, fv, np.nan)
            elif has_3 and v3 is not None and m3_fin is not None:
                out[rows] = np.where(m3_fin, v3, np.nan)
            stats["n_backfilled"] += 1
        else:
            stats["n_skipped"] += 1
    return out, stats


def paired_ci(cand: np.ndarray, base: np.ndarray, mask: np.ndarray, *, n_boot: int = 10000, seed: int = 20261213) -> dict[str, Any]:
    c = np.asarray(cand, dtype=np.float64)[mask]
    b = np.asarray(base, dtype=np.float64)[mask]
    d = c - b
    n = int(len(d))
    if n == 0:
        return {"n": 0, "base": 0.0, "cand": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0, "ties": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    return {
        "n": n,
        "base": round(float(b.mean()), 6),
        "cand": round(float(c.mean()), 6),
        "delta": round(float(d.mean()), 6),
        "ci_lo": round(float(np.quantile(boots, 0.025)), 6),
        "ci_hi": round(float(np.quantile(boots, 0.975)), 6),
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
    }


def _rank_of(vals: np.ndarray, ans: np.ndarray) -> float:
    a_val = float(vals[ans].max())
    n_gt = int((vals > a_val + 1e-12).sum())
    n_eq = int(((np.abs(vals - a_val) <= 1e-12) & (~ans)).sum())
    return 1.0 + n_gt + 0.5 * n_eq


def compute_standalone_mrr(
    sl_df: pd.DataFrame,
    scores_col: np.ndarray,
    n_mol: int,
) -> tuple[np.ndarray, np.ndarray]:
    s_mol = sl_df["mol_idx"].to_numpy(dtype=np.int64)
    is_ans = sl_df["is_answer"].to_numpy(dtype=bool)
    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    rr = np.zeros(n_mol, dtype=np.float64)
    top1 = np.zeros(n_mol, dtype=np.float64)
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a == 0:
            continue
        rows = order[a:b]
        ans = is_ans[rows]
        if not ans.any():
            continue
        vals = np.nan_to_num(scores_col[rows], nan=-1e9)
        r = _rank_of(vals, ans)
        rr[mi] = 1.0 / r if r <= 25.0 else 0.0
        top1[mi] = 1.0 if r == 1.0 else 0.0
    return rr, top1


def compute_spearman_orthogonality(
    sl_df: pd.DataFrame,
    fg3_col: np.ndarray,
    ref_col: np.ndarray,
    slices: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Per-molecule Spearman r (all-shortlist & same-formula) against a reference forward model."""
    df = sl_df[["mol_idx", "formula_key", "is_answer"]].copy()
    df["fg3"] = fg3_col
    df["ref"] = ref_col
    n_mol = int(df["mol_idx"].max()) + 1
    rho_all = np.full(n_mol, np.nan, dtype=np.float64)
    rho_sf = np.full(n_mol, np.nan, dtype=np.float64)
    for mi, g in df.groupby("mol_idx", sort=False):
        mv = np.nan_to_num(g["fg3"].to_numpy(np.float64), nan=0.0)
        rv = np.nan_to_num(g["ref"].to_numpy(np.float64), nan=0.0)
        if np.std(mv) > 1e-12 and np.std(rv) > 1e-12:
            r, _ = spearmanr(mv, rv)
            if np.isfinite(r):
                rho_all[int(mi)] = float(r)
        ans = g["is_answer"].to_numpy(bool)
        if ans.any():
            fk = g.loc[ans, "formula_key"].iloc[0]
            sf = g[g["formula_key"] == fk]
            if len(sf) >= 3:
                ms = np.nan_to_num(sf["fg3"].to_numpy(np.float64), nan=0.0)
                rs = np.nan_to_num(sf["ref"].to_numpy(np.float64), nan=0.0)
                if np.std(ms) > 1e-12 and np.std(rs) > 1e-12:
                    r2, _ = spearmanr(ms, rs)
                    if np.isfinite(r2):
                        rho_sf[int(mi)] = float(r2)

    out: dict[str, Any] = {}
    for name, mask in slices.items():
        a = rho_all[mask]
        a = a[np.isfinite(a)]
        s = rho_sf[mask]
        s = s[np.isfinite(s)]
        out[name] = {
            "n_all": int(len(a)),
            "median_spearman_all": round(float(np.median(a)) if len(a) else float("nan"), 4),
            "mean_spearman_all": round(float(np.mean(a)) if len(a) else float("nan"), 4),
            "n_sf": int(len(s)),
            "median_spearman_sf": round(float(np.median(s)) if len(s) else float("nan"), 4),
        }
    return out


def compute_exposure_did(
    sl_df: pd.DataFrame,
    mols: pd.DataFrame,
    fg3_scores: np.ndarray,
    flare_v2_scores: np.ndarray,
    pack_mols_path: Path,
) -> dict[str, Any]:
    """Compute S0-2 `exposure_did_vs_flare_v2` across ALL 4 leak-free dev04 datasets."""
    if not pack_mols_path.is_file():
        return {"status": "skipped_missing_pack_mols"}
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    pm = pq.read_table(pack_mols_path, columns=["ik14", "is_val", "has_non_e180"]).to_pandas()
    tr = pm[~pm["is_val"].astype(bool)]
    train_sets = {
        "train_all": set(tr["ik14"].astype(str)),
        "train_non_e180": set(tr.loc[tr["has_non_e180"].astype(bool), "ik14"].astype(str)),
    }

    sub = sl_df[["dataset", "molecule_id", "key", "smiles", "is_answer"]].copy().reset_index(drop=True)
    sub["sig"] = fg3_scores
    sub["flare_v2"] = flare_v2_scores
    mol_scaf = dict(zip(mols["molecule_id"].astype(str), mols["molecule_id"].astype(str)))
    if "scaffold_group_id" in mols.columns:
        mol_scaf = dict(zip(mols["molecule_id"].astype(str), mols["scaffold_group_id"].astype(str)))
    sub["scaffold_group_id"] = sub["molecule_id"].astype(str).map(mol_scaf)

    ans_keys = set(sub.loc[sub["is_answer"].astype(bool), "key"].astype(str).str[:14])
    ans_ov = len(ans_keys & train_sets["train_all"])
    assert ans_ov == 0, f"LEAKAGE in exposure check: {ans_ov} dev04 answers in Stage-1 train!"

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    fp_cache: dict[str, Any] = {}

    def _fp(smi: str):
        f = fp_cache.get(smi)
        if f is None:
            m = Chem.MolFromSmiles(smi)
            f = gen.GetFingerprint(m) if m is not None else None
            fp_cache[smi] = f
        return f

    tani = np.zeros(len(sub), dtype=np.float64)
    for (_ds, _mid), grp in sub.groupby(["dataset", "molecule_id"], sort=False):
        ans_rows = grp[grp["is_answer"].astype(bool)]
        if ans_rows.empty:
            continue
        afp = _fp(str(ans_rows["smiles"].iloc[0]))
        if afp is None:
            continue
        for idx, smi in zip(grp.index, grp["smiles"].astype(str)):
            rfp = _fp(smi)
            if rfp is not None:
                tani[idx] = DataStructs.TanimotoSimilarity(afp, rfp)
    sub["tbin"] = pd.cut(tani, bins=[-0.01, 0.3, 0.5, 0.7, 1.01], labels=False).astype(int)
    r_ik14 = sub["key"].astype(str).str[:14]

    out: dict[str, Any] = {"n_rows": int(len(sub)), "dev04_answer_train_overlap": int(ans_ov)}
    for name, tset in train_sets.items():
        df_i = sub.copy()
        df_i["exposure"] = np.where(r_ik14.isin(tset), "train_pos", "unseen")
        res_i = SS.exposure_did(df_i, "sig", "flare_v2", n_boot=2000)
        res_i["n_seen_decoys"] = int(((df_i["exposure"] == "train_pos") & (~df_i["is_answer"].astype(bool))).sum())
        out[name] = res_i
    return out


def load_stack_context(
    *,
    up16_pack_dir: Path,
    up16_scored_dir: Path,
    w18b_scores_pq: Path,
) -> dict[str, Any]:
    """Load `dev04_cube` + `up16` cached signals for exact `0.501` AND `w22b` replay."""
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    DC.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]

    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)
    mids_all = mols["molecule_id"].astype(str).tolist()
    want_mids = set(mids_all)
    mid_to_idx = {mid: i for i, mid in enumerate(mids_all)}

    sl_df = pd.read_parquet(up16_pack_dir / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(up16_pack_dir / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(up16_scored_dir / "pair_index.parquet")
    ps_e4 = pd.read_parquet(up16_scored_dir / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(up16_scored_dir / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(up16_scored_dir / "per_scan_w13c1.parquet")
    ps_g2 = pd.read_parquet(up16_scored_dir / "per_scan_glacier_v2.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(up16_pack_dir, up16_scored_dir, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {
        int(mi): g["cand_row_idx"].to_numpy(np.int32)
        for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)
    }
    sc_by_mol = {
        int(mi): g["scan_global_id"].to_numpy(np.int32)
        for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)
    }
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    n_cands = len(sl_df)

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")

    extra_cols = [c for c in ("smiles", "is_answer", "formula_key", "formula_rank", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana") if c not in sl_df.columns]
    sl_full = sl_df.merge(
        base[[*KEY_COLS, *extra_cols]], on=list(KEY_COLS), how="left", validate="one_to_one"
    ).merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    P = {
        "u": PoolPolicy("u", adduct_tier="uniform"),
        "fe": PoolPolicy("fe", adduct_tier="formate_equal"),
        "l10": PoolPolicy("l10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "l15": PoolPolicy("l15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "l100": PoolPolicy("l100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_arrays = [ps_e4[k].to_numpy(np.float64) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(a, scans_df, mol_slices, n_cands, P["l10"]) for a in rk_arrays],
        s_mol, mode="zscore_mean",
    )
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["u"])
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l15"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, P["l100"])
    zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
    zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)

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

    def build_sp_forward(
        fiora_col: np.ndarray | None,
        fg3_col: np.ndarray | None,
        *,
        w_fiora: float = 0.14,
        w_fg3: float = 0.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        g2_use, bstats = blend_three_forward_into_glacier_slot(
            g2_v, fiora_col, fg3_col, s_mol, n_mol, w_fiora=w_fiora, w_fg3=w_fg3, fill_na_k=True
        )
        base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_use), c_w * g2_use, 0.0)
        sp_cv2, _ = scv2.apply_combiner(
            cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
            {"ranker": rk_v, "glacier": g2_use, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor, regimes,
        )
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        return sp_out - fla_sl, bstats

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

    ds_ctx_cache: dict[str, Any] = {}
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
        molecules_ds = mol_meta_by_id.loc[mols_ds].reset_index(drop=True)
        lib_by_mode = {}
        for mode in ("noref", "twins", "nolib"):
            if mode == "nolib":
                lib_by_mode[mode] = (None, 0.75)
            else:
                ctx_tmp = {
                    "mode": mode, "mols": mols_ds, "mol_arr": mol_arr_ds, "short": short_ds,
                    "tot": tot_non_sl.copy(), "lib_sim": None, "lib_cut": 0.75,
                    "candidates": sub, "molecules": molecules_ds, "spec": base_arr_spec,
                }
                _, lib_v, cut_v = apply_t1a_v2_library(ds, ctx_tmp)
                lib_by_mode[mode] = (lib_v, cut_v)
        ds_ctx_cache[ds] = {
            "sub": sub, "mols": mols_ds, "mol_arr": mol_arr_ds, "n_mol": len(mols_ds),
            "mol_global_idx": np.array([mid_to_idx[m] for m in mols_ds], dtype=np.int64),
            "short": short_ds, "sl_pos": sl_pos_ds, "tot_non_sl": tot_non_sl, "pf_fla_sl": pf_fla_sl,
            "frank": sub["formula_rank"].to_numpy(np.int64), "is_ans": sub["is_answer"].to_numpy(dtype=bool),
            "molecules": molecules_ds, "lib_by_mode": lib_by_mode,
        }

    def eval_sp_stacks(sp_short: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        res_0501 = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}
        res_w22b = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}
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
                _, rr_501 = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_m, d["frank"], d["is_ans"], lib_arr=lib_m, cutoff=cut_m)
                res_0501[mode][d["mol_global_idx"]] = np.nan_to_num(rr_501, nan=0.0)

                tot_g, lib_g, cut_g = apply_promotion_guard_to_hook_outputs(
                    tot_m, lib_m, cut_m, mode=mode, guard="a4b_dem_b2_s25_t95"
                )
                _, rr_22b = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_g, d["frank"], d["is_ans"], lib_arr=lib_g, cutoff=cut_g)
                res_w22b[mode][d["mol_global_idx"]] = np.nan_to_num(rr_22b, nan=0.0)
        return {"stack_0501": res_0501, "stack_w22b": res_w22b}

    def align_parquet(pq_path: Path, prefix: str) -> dict[str, np.ndarray]:
        df = pq.read_table(pq_path).to_pandas()
        m = sl_full[["dataset", "molecule_id", "key", "orig_row"]].merge(
            df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
        )
        assert len(m) == n_cands
        return {c: m[c].to_numpy(dtype=np.float64) for c in df.columns if c.startswith(prefix)}

    w18b_cols = align_parquet(w18b_scores_pq, "fiora_")
    g2_bf = np.where(np.isfinite(g2_v), g2_v, ic_sl * 1.2003)

    ds_mols = mols["dataset"].astype(str).to_numpy()
    pol_mols = mols["polarity"].astype(str).to_numpy()
    nak_mols = mols["has_na_k"].fillna(False).to_numpy(dtype=bool)
    pco_mols = mols["pubchem_only"].fillna(False).to_numpy(dtype=bool)
    slices = {
        "enveda_168": ds_mols == "enveda_natural_products",
        "enveda_pos_only": (ds_mols == "enveda_natural_products") & (pol_mols == "pos_only"),
        "enveda_neg_only": (ds_mols == "enveda_natural_products") & (pol_mols == "neg_only"),
        "enveda_has_na_k": (ds_mols == "enveda_natural_products") & nak_mols,
        "timsbench_17": ds_mols == "timsbench_plant_standards",
        "public_np": ds_mols == "public_natural_products",
        "gnps_timstof": ds_mols == "gnps_timstof_stress",
        "pubchem_only": pco_mols,
        "dev04_all": np.ones(n_mol, dtype=bool),
    }
    return {
        "mols": mols,
        "folds": mols["fold"].astype(str).to_numpy(),
        "n_mol": n_mol,
        "sl_full": sl_full,
        "s_mol": s_mol,
        "g2_v": g2_v,
        "g2_bf": g2_bf,
        "f2_v": f2_v,
        "fla_sl": fla_sl,
        "w18b_cols": w18b_cols,
        "slices": slices,
        "build_sp_forward": build_sp_forward,
        "eval_sp_stacks": eval_sp_stacks,
        "align_parquet": align_parquet,
    }


def _nested_oof_select(
    grid_runs: dict[str, dict[str, dict[str, np.ndarray]]],
    base_res: dict[str, dict[str, np.ndarray]],
    folds: np.ndarray,
    slices: dict[str, np.ndarray],
    n_mol: int,
) -> dict[str, Any]:
    oof_rep: dict[str, Any] = {}
    keys = list(grid_runs.keys())
    for stk in ("stack_0501", "stack_w22b"):
        oof_rr = {mode: np.zeros(n_mol, dtype=np.float64) for mode in ("noref", "twins", "nolib")}
        chosen_k: dict[str, str] = {}
        for f in DEV_FOLDS:
            f_str = str(f)
            tr_mask = folds != f_str
            te_mask = folds == f_str
            assert tr_mask.any() and te_mask.any(), f"Empty fold mask for fold={f_str!r}"
            best_k = max(keys, key=lambda k: float(grid_runs[k][stk]["noref"][tr_mask].mean()))
            chosen_k[f"fold_{f_str}"] = best_k
            for mode in ("noref", "twins", "nolib"):
                oof_rr[mode][te_mask] = grid_runs[best_k][stk][mode][te_mask]
        oof_rep[stk] = {
            "chosen_by_fold": chosen_k,
            "metrics": {
                mode: {sl: paired_ci(oof_rr[mode], base_res[stk][mode], mask) for sl, mask in slices.items()}
                for mode in ("noref", "twins", "nolib")
            },
        }
    return oof_rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="100% leak-free Stage-1 evaluation for Wave 29A FIORA-Graphormer v3.")
    ap.add_argument("--w29a-scores", type=Path, default=OUT / "w29a_fiora_g3_graphormer" / "colab_out" / "full" / "dev04_scores_full_best.parquet")
    ap.add_argument("--w29a-record", type=Path, default=OUT / "w29a_fiora_g3_graphormer" / "colab_out" / "full" / "fiora_g3_best.record.json")
    ap.add_argument("--w29a-eval-report", type=Path, default=OUT / "w29a_fiora_g3_graphormer" / "colab_out" / "full" / "eval_full_report_best.json")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--up16-pack", type=Path, default=DEFAULT_UP16_PACK)
    ap.add_argument("--up16-scored", type=Path, default=DEFAULT_UP16_SCORED)
    ap.add_argument("--w18b-scores", type=Path, default=DEFAULT_W18B_SCORES)
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "eval_stage1_report.json")
    ap.add_argument("--check-baseline-only", action="store_true", help="0-CU pre-GPU check verifying exact 0.501 & w22b baselines.")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    ctx = load_stack_context(
        up16_pack_dir=args.up16_pack,
        up16_scored_dir=args.up16_scored,
        w18b_scores_pq=args.w18b_scores,
    )
    slices = ctx["slices"]
    folds = ctx["folds"]
    n_mol = ctx["n_mol"]

    fiora_u16 = ctx["w18b_cols"]["fiora_u16_hybrid"]
    sp_base, base_bstats = ctx["build_sp_forward"](fiora_u16, None, w_fiora=0.14, w_fg3=0.0)
    base_res = ctx["eval_sp_stacks"](sp_base)

    base_summary = {
        stk: {
            mode: {
                sl: round(float(base_res[stk][mode][mask].mean()), 6)
                for sl, mask in slices.items()
            }
            for mode in ("noref", "twins", "nolib")
        }
        for stk in ("stack_0501", "stack_w22b")
    }
    _log(
        f"Baseline 0.501 noref: Enveda={base_summary['stack_0501']['noref']['enveda_168']:.5f} "
        f"TIMS={base_summary['stack_0501']['noref']['timsbench_17']:.5f} "
        f"PubNP={base_summary['stack_0501']['noref']['public_np']:.5f} "
        f"GNPS={base_summary['stack_0501']['noref']['gnps_timstof']:.5f} | "
        f"w22b Enveda={base_summary['stack_w22b']['noref']['enveda_168']:.5f}"
    )

    if args.check_baseline_only:
        out = {
            "mode": "check_baseline_only",
            "elapsed_s": round(time.monotonic() - t0, 1),
            "baseline_blend_stats": base_bstats,
            "baselines": base_summary,
        }
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    fg3_cols = ctx["align_parquet"](args.w29a_scores, "fg3_")
    if "fg3_u16_hybrid" in fg3_cols and "fg3_u16_entropy" in fg3_cols:
        fg3_cols["fg3_u16_hyb_ent_mix"] = 0.5 * fg3_cols["fg3_u16_hybrid"] + 0.5 * fg3_cols["fg3_u16_entropy"]
    report: dict[str, Any] = {
        "schema_version": "w29a_stage1_eval/v1",
        "w29a_scores": str(args.w29a_scores),
        "baselines": base_summary,
    }

    # 1. Model health & GPU report checks
    if args.w29a_record.is_file():
        rec = json.loads(args.w29a_record.read_text())
        mh_fail = MH.check_record(rec)
        report["model_health"] = {
            "pass": len(mh_fail) == 0,
            "failures": mh_fail,
            "min_rel_l2": round(float(min(rec.get("rel_l2", {"_": 0.0}).values())), 6),
        }
    if args.w29a_eval_report.is_file():
        gpu_rep = json.loads(args.w29a_eval_report.read_text())
        report["p3_blind_max_abs"] = gpu_rep.get("p3_blind_max_abs")
        report["p3_stereo_max_abs_diff"] = gpu_rep.get("p3_stereo_max_abs_diff")
        report["p3_pass"] = gpu_rep.get("p3_pass")
        report["gpu_cpu_parity"] = gpu_rep.get("gpu_cpu_parity")
        report["parity_pass"] = gpu_rep.get("parity_pass")
        report["metasci_zs"] = gpu_rep.get("metasci_zs")

    # 2. Standalone MRR@25 across all signals
    g2_rr, _ = compute_standalone_mrr(ctx["sl_full"], ctx["g2_bf"], n_mol)
    fi_rr, _ = compute_standalone_mrr(ctx["sl_full"], fiora_u16, n_mol)
    standalone: dict[str, Any] = {
        "glacier_v2_bf": {sl: round(float(g2_rr[m].mean()), 5) for sl, m in slices.items()},
        "fiora_v2_u16_hybrid": {sl: round(float(fi_rr[m].mean()), 5) for sl, m in slices.items()},
    }
    for sig in ("fg3_u16_hybrid", "fg3_u16_entropy", "fg3_u16_cosine", "fg3_u16_hyb_ent_mix", "fg3_u3_hybrid"):
        if sig in fg3_cols:
            rr, top1 = compute_standalone_mrr(ctx["sl_full"], fg3_cols[sig], n_mol)
            standalone[sig] = {
                sl: {"mrr25": round(float(rr[m].mean()), 5), "top1": round(float(top1[m].mean()), 5)}
                for sl, m in slices.items()
            }
    report["standalone"] = standalone

    # 2b. Standalone mass (>300 Da, >500 Da) & per-adduct highlights (Enveda 168 + dev04_all)
    mols_df = ctx["mols"]
    nmass = pd.to_numeric(mols_df["neutral_mass"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    add_csv = mols_df["adducts_csv"].fillna("").astype(str).tolist()
    ds_arr = mols_df["dataset"].astype(str).to_numpy()
    is_env = ds_arr == "enveda_natural_products"

    def _has_adduct(tok: str) -> np.ndarray:
        return np.array([tok in {x.strip() for x in s.split(",") if x.strip()} for s in add_csv], dtype=bool)

    extra_slices: dict[str, np.ndarray] = {
        "enveda_gt300da": is_env & (nmass > 300.0),
        "enveda_gt500da": is_env & (nmass > 500.0),
        "dev04_gt300da": nmass > 300.0,
        "dev04_gt500da": nmass > 500.0,
        "dev04_adduct_M+H": _has_adduct("[M+H]+"),
        "dev04_adduct_M-H": _has_adduct("[M-H]-"),
        "dev04_adduct_M+Na": _has_adduct("[M+Na]+"),
        "dev04_adduct_M+K": _has_adduct("[M+K]+"),
        "dev04_adduct_M+NH4": _has_adduct("[M+NH4]+"),
        "dev04_adduct_M+FA-H": _has_adduct("[M+CH2O2-H]-"),
        "dev04_adduct_M-H2O+H": _has_adduct("[M-H2O+H]+"),
        "enveda_adduct_M+H": is_env & _has_adduct("[M+H]+"),
        "enveda_adduct_M-H": is_env & _has_adduct("[M-H]-"),
        "enveda_adduct_M+Na": is_env & _has_adduct("[M+Na]+"),
        "enveda_adduct_M+K": is_env & _has_adduct("[M+K]+"),
        "enveda_adduct_M+FA-H": is_env & _has_adduct("[M+CH2O2-H]-"),
    }
    fg3_hyb_rr, _ = compute_standalone_mrr(ctx["sl_full"], fg3_cols["fg3_u16_hybrid"], n_mol)
    fg3_ent_rr, _ = compute_standalone_mrr(ctx["sl_full"], fg3_cols["fg3_u16_entropy"], n_mol)
    extra_standalone: dict[str, Any] = {}
    for sname, smask in extra_slices.items():
        cnt = int(smask.sum())
        if cnt == 0:
            continue
        extra_standalone[sname] = {
            "n": cnt,
            "glacier_v2_bf": round(float(g2_rr[smask].mean()), 5),
            "fiora_v2_u16_hybrid": round(float(fi_rr[smask].mean()), 5),
            "fg3_u16_hybrid": round(float(fg3_hyb_rr[smask].mean()), 5),
            "fg3_u16_entropy": round(float(fg3_ent_rr[smask].mean()), 5),
            "fg3_hyb_minus_fiora_v2": round(float((fg3_hyb_rr[smask] - fi_rr[smask]).mean()), 5),
            "fg3_ent_minus_fiora_v2": round(float((fg3_ent_rr[smask] - fi_rr[smask]).mean()), 5),
        }
    report["standalone_mass_and_adduct_slices"] = extra_standalone

    # 3. Genuine Architectural Orthogonality (Spearman vs GLACIER v2 AND vs FIORA v2)
    fg3_main = fg3_cols["fg3_u16_hybrid"]
    report["orthogonality_vs_glacier_v2"] = compute_spearman_orthogonality(ctx["sl_full"], fg3_main, ctx["g2_bf"], slices)
    report["orthogonality_vs_fiora_v2"] = compute_spearman_orthogonality(ctx["sl_full"], fg3_main, fiora_u16, slices)

    # 4. Full-Stack Integration: BOTH Mode A (`replace_fiora`) AND Mode B (`three_way_add`)
    replace_sweeps: dict[str, Any] = {}
    replace_oof: dict[str, Any] = {}
    threeway_sweeps: dict[str, Any] = {}
    threeway_oof: dict[str, Any] = {}

    for sig in ("fg3_u16_hybrid", "fg3_u16_entropy", "fg3_u16_hyb_ent_mix"):
        if sig not in fg3_cols:
            continue
        fg3_arr = fg3_cols[sig]

        # Mode A: Replace FIORA v2 (`w_fiora = 0.0`, sweeping `w_fg3`)
        rep_runs: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        rep_grid: dict[str, Any] = {}
        for w3 in REPLACE_WEIGHT_GRID:
            tag = f"wf0.00_w3_{w3:.2f}"
            sp_w, bstats_w = ctx["build_sp_forward"](None, fg3_arr, w_fiora=0.0, w_fg3=w3)
            res_w = ctx["eval_sp_stacks"](sp_w)
            rep_runs[tag] = res_w
            rep_grid[tag] = {
                "stdR_max_std_err": bstats_w["max_std_err"],
                "stdR_max_mean_err": bstats_w["max_mean_err"],
                "stack_0501": {
                    mode: {sl: paired_ci(res_w["stack_0501"][mode], base_res["stack_0501"][mode], mask) for sl, mask in slices.items()}
                    for mode in ("noref", "twins", "nolib")
                },
                "stack_w22b": {
                    mode: {sl: paired_ci(res_w["stack_w22b"][mode], base_res["stack_w22b"][mode], mask) for sl, mask in slices.items()}
                    for mode in ("noref", "twins", "nolib")
                },
            }
        replace_sweeps[sig] = rep_grid
        replace_oof[sig] = _nested_oof_select(rep_runs, base_res, folds, slices, n_mol)

        # Mode B: 3-Way Forward Slot (`GLACIER v2 + FIORA v2 + FIORA-G3`)
        tw_runs: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        tw_grid: dict[str, Any] = {}
        for wf, w3 in THREE_WAY_GRID:
            tag = f"wf{wf:.2f}_w3_{w3:.2f}"
            sp_w, bstats_w = ctx["build_sp_forward"](fiora_u16, fg3_arr, w_fiora=wf, w_fg3=w3)
            res_w = ctx["eval_sp_stacks"](sp_w)
            tw_runs[tag] = res_w
            tw_grid[tag] = {
                "stdR_max_std_err": bstats_w["max_std_err"],
                "stdR_max_mean_err": bstats_w["max_mean_err"],
                "stack_0501": {
                    mode: {sl: paired_ci(res_w["stack_0501"][mode], base_res["stack_0501"][mode], mask) for sl, mask in slices.items()}
                    for mode in ("noref", "twins", "nolib")
                },
                "stack_w22b": {
                    mode: {sl: paired_ci(res_w["stack_w22b"][mode], base_res["stack_w22b"][mode], mask) for sl, mask in slices.items()}
                    for mode in ("noref", "twins", "nolib")
                },
            }
        threeway_sweeps[sig] = tw_grid
        threeway_oof[sig] = _nested_oof_select(tw_runs, base_res, folds, slices, n_mol)

    report["replace_fiora_sweep"] = replace_sweeps
    report["replace_fiora_nested_5fold_oof"] = replace_oof
    report["three_way_forward_slot_sweep"] = threeway_sweeps
    report["three_way_nested_5fold_oof"] = threeway_oof

    # 4b. Pure-spectral (NO prior, NO library) forward-slot & full-spectral-stack evaluation
    #     Isolates true neural spectral lift on novel / zero-prior natural products!
    base_spec_rr, _ = compute_standalone_mrr(ctx["sl_full"], sp_base + ctx["fla_sl"], n_mol)
    g2_f2_base, _ = blend_three_forward_into_glacier_slot(
        ctx["g2_v"], fiora_u16, None, ctx["s_mol"], n_mol, w_fiora=0.14, w_fg3=0.0, fill_na_k=True
    )
    fwd_base_rr, _ = compute_standalone_mrr(ctx["sl_full"], g2_f2_base, n_mol)
    pure_spec_report: dict[str, Any] = {
        "baseline_forward_slot_g2_plus_014_f2": {sl: round(float(fwd_base_rr[m].mean()), 5) for sl, m in slices.items()},
        "baseline_full_spectral_no_prior": {sl: round(float(base_spec_rr[m].mean()), 5) for sl, m in slices.items()},
        "configs": {},
    }
    for cname, sig_k, wf, w3 in (
        ("replace_hyb_w020", "fg3_u16_hybrid", 0.0, 0.20),
        ("replace_ent_w020", "fg3_u16_entropy", 0.0, 0.20),
        ("replace_ent_w032", "fg3_u16_entropy", 0.0, 0.32),
        ("3way_hyb_wf010_w3_014", "fg3_u16_hybrid", 0.10, 0.14),
        ("3way_hyb_wf007_w3_021", "fg3_u16_hybrid", 0.07, 0.21),
        ("3way_ent_wf007_w3_021", "fg3_u16_entropy", 0.07, 0.21),
        ("3way_ent_wf014_w3_018", "fg3_u16_entropy", 0.14, 0.18),
        ("3way_mix_wf007_w3_021", "fg3_u16_hyb_ent_mix", 0.07, 0.21),
    ):
        if sig_k not in fg3_cols:
            continue
        arr_c = fg3_cols[sig_k]
        fwd_c, _ = blend_three_forward_into_glacier_slot(
            ctx["g2_v"], fiora_u16 if wf > 0 else None, arr_c, ctx["s_mol"], n_mol,
            w_fiora=wf, w_fg3=w3, fill_na_k=True,
        )
        sp_c, _ = ctx["build_sp_forward"](fiora_u16 if wf > 0 else None, arr_c, w_fiora=wf, w_fg3=w3)
        fwd_rr, _ = compute_standalone_mrr(ctx["sl_full"], fwd_c, n_mol)
        spec_rr, _ = compute_standalone_mrr(ctx["sl_full"], sp_c + ctx["fla_sl"], n_mol)
        pure_spec_report["configs"][cname] = {
            "forward_slot_vs_g2_f2": {sl: paired_ci(fwd_rr, fwd_base_rr, m) for sl, m in slices.items()},
            "full_spectral_no_prior_vs_0501": {sl: paired_ci(spec_rr, base_spec_rr, m) for sl, m in slices.items()},
        }
    report["pure_spectral_no_prior"] = pure_spec_report

    # 5. S0-2 Exposure DiD on ALL 4 leak-free dev04 datasets
    report["exposure_did_s0_2"] = compute_exposure_did(
        ctx["sl_full"], ctx["mols"], fg3_main, ctx["f2_v"], args.pack_dir / "molecules.parquet"
    )
    report["elapsed_s"] = round(time.monotonic() - t0, 1)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    _log(f"Wrote Stage-1 evaluation report to {args.out_json} in {report['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
