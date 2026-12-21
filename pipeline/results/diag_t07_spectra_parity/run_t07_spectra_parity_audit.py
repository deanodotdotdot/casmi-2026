"""Astra CPU-Only Dev-Score Provenance Audit: T07/T33 W13-C1 Same-Input `up_to_3` + `read_spectra` Replay.

Strict locks:
  - CPU only (1-2 threads: OMP_NUM_THREADS=1, torch.set_num_threads(2), single process, nice -n 15).
  - 0 CU, 0 CASMI reads, 0 sealed_1_3 reads, 0 external_check rows, 0 production code edits.
  - Dev folds 0-4 ONLY (`enveda_natural_products` [168 mols] and `timsbench_plant_standards` [17 mols]).
  - Uses `pipeline.evaluation.cube_hooks.shortlist_indices` (never `np.asarray(ctx["short"], dtype=bool)`),
    `extract_shortlist_spectral_base`, and `apply_conditional_pubchem_blend` (exact `stdR == 1.0`,
    `0%` prior shrinkage, frozen T33 weights, zero fitting).
  - Explicitly labels `timsbench_plant_standards/up_to_3_spectra/spectra/spectra.parquet` as a
    conditional-adduct parity view against `dev04_cube` (raw `up_to_16` has 73 unlabeled scans all
    filtered out by `read_spectra`).
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge  # noqa: E402
from pipeline.evaluation.cube_hooks import (  # noqa: E402
    apply_conditional_pubchem_blend,
    assert_no_casmi_dataset,
    extract_shortlist_spectral_base,
    shortlist_indices,
    shortlist_zscore,
)
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import compute_molecule_weight  # noqa: E402
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer  # noqa: E402
from pipeline.subformula_ranker.tokenizer import ADDUCT_TO_ID  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
REPORT_JSON = OUT_DIR / "t07_spectra_parity_report.json"

CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
CACHED_T07_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"
EVAL_INDEX_JSON = INPUTS / "evaluation" / "index.json"

TARGET_DATASETS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards")
DEV_FOLDS: set[str] = {"0", "1", "2", "3", "4"}
MODES: tuple[str, ...] = ("noref", "twins")

# Frozen T33 / T07 weights (ZERO fitting or selection)
T33_COND_MODE = "mol_top1_pubchem"
T33_W_BASE = 0.02
T33_W_PUB = 0.35
T33_H1_FRAC = 0.25

T07_W_UNIFORM = 0.015
T07_H1_FRAC = 0.25

WEIGHT_CURVE_WPUBS: tuple[float, ...] = (0.015, 0.02, 0.05, 0.10, 0.20, 0.35)
BOOT_DRAWS = 2000
BOOT_SEED = 20261206


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_annotated_keys() -> set[str]:
    df = pq.read_table(FLAGS_PQ).to_pandas()
    ann = np.zeros(len(df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in df.columns:
            ann |= df[col].fillna(False).to_numpy(dtype=bool)
    return set(df.loc[ann, "key"].astype(str).tolist())


def _build_mol_spectra_from_read_spectra(
    spectra_path: Path,
    molecules: list[str],
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Exact replica of `apply_stage_subformula_ranker` in `pipeline/subformula_ranker/scorer.py:767-791`."""
    sfr_spec = read_spectra(spectra_path, molecules, ranker_columns=True)
    mol_spectra: dict[int, list[dict[str, Any]]] = {}
    s_off = sfr_spec["off"]
    energies = sfr_spec.get("energies")
    polarities = sfr_spec.get("polarity")
    for si in range(len(sfr_spec["mol"])):
        mi = int(sfr_spec["mol"][si])
        a0, a1 = int(s_off[si]), int(s_off[si + 1])
        adduct_str = str(sfr_spec["adduct"][si])
        if polarities is not None and polarities[si] is not None:
            pol_val: str | None = str(polarities[si])
        elif adduct_str.endswith("+"):
            pol_val = "positive"
        elif adduct_str.endswith("-"):
            pol_val = "negative"
        else:
            pol_val = None
        mol_spectra.setdefault(mi, []).append({
            "mzs": sfr_spec["mz"][a0:a1],
            "intensities": sfr_spec["it"][a0:a1],
            "precursor_mz": float(sfr_spec["precursor_mz"][si]),
            "adduct": adduct_str,
            "polarity": pol_val,
            "collision_energy_ev": energies[si] if energies is not None else None,
        })
    return mol_spectra, sfr_spec


def _build_mol_spectra_direct(
    spectra_path: Path,
    molecules: list[str],
) -> tuple[dict[int, list[dict[str, Any]]], pd.DataFrame]:
    """Exact replica of direct parquet loader in `rescore_dev04_bugfixed.py:155-181`."""
    mp = {m: i for i, m in enumerate(molecules)}
    schema_cols = set(pq.read_schema(spectra_path).names)
    mz_col = "ms2_mzs" if "ms2_mzs" in schema_cols else "mzs"
    it_col = "ms2_normalized_intensities" if "ms2_normalized_intensities" in schema_cols else "intensities"
    cols = ["molecule_id", mz_col, it_col, "precursor_mz", "adduct"]
    if "collision_energy_ev" in schema_cols:
        cols.append("collision_energy_ev")
    elif "collision_energies" in schema_cols:
        cols.append("collision_energies")
    sdf = pq.read_table(spectra_path, columns=cols).to_pandas()
    sdf["molecule_id"] = sdf["molecule_id"].astype(str)
    sdf = sdf[sdf["molecule_id"].isin(mp)].reset_index(drop=True)

    ce_col = "collision_energy_ev" if "collision_energy_ev" in sdf.columns else (
        "collision_energies" if "collision_energies" in sdf.columns else None
    )
    mol_spectra: dict[int, list[dict[str, Any]]] = {}
    for _, r in sdf.iterrows():
        mi = mp[str(r["molecule_id"])]
        mol_spectra.setdefault(mi, []).append({
            "mzs": np.asarray(r[mz_col] if r[mz_col] is not None else [], dtype=np.float64),
            "intensities": np.asarray(r[it_col] if r[it_col] is not None else [], dtype=np.float64),
            "precursor_mz": float(r["precursor_mz"]),
            "adduct": str(r["adduct"]),
            "collision_energy_ev": r[ce_col] if ce_col is not None else None,
        })
    return mol_spectra, sdf


def _summarize_counts(vals: list[int]) -> dict[str, Any]:
    if not vals:
        return {"min": 0, "median": 0.0, "mean": 0.0, "max": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "min": int(np.min(arr)),
        "median": round(float(np.median(arr)), 2),
        "mean": round(float(np.mean(arr)), 3),
        "max": int(np.max(arr)),
    }


def _provenance_for_source(
    ds: str,
    source_name: str,
    spectra_path: Path,
    molecules: list[str],
) -> tuple[dict[str, Any], dict[int, list[dict[str, Any]]], dict[int, list[dict[str, Any]]], dict[str, int], dict[str, int]]:
    """Inspect raw parquet vs `read_spectra(..., ranker_columns=True)` on `molecules`."""
    direct_mol_spec, sdf_raw = _build_mol_spectra_direct(spectra_path, molecules)
    rs_mol_spec, sfr_spec = _build_mol_spectra_from_read_spectra(spectra_path, molecules)

    raw_adduct_counts = Counter(
        "<null>" if pd.isna(v) else str(v) for v in sdf_raw["adduct"].tolist()
    )
    raw_norm_in_adducts = 0
    raw_norm_not_in_adducts = 0
    raw_adduct_to_id_known = 0
    raw_adduct_to_id_unknown = 0
    for v in sdf_raw["adduct"].tolist():
        s_raw = "" if pd.isna(v) else str(v)
        if ADDUCT_TO_ID.get(s_raw, -1) >= 0:
            raw_adduct_to_id_known += 1
        else:
            raw_adduct_to_id_unknown += 1
        na = norm_adduct(None if pd.isna(v) else v)
        if na in ADDUCTS:
            raw_norm_in_adducts += 1
        else:
            raw_norm_not_in_adducts += 1

    rs_adduct_counts = Counter(str(a) for a in sfr_spec["adduct"])
    raw_scans_per_mol = {m: len(direct_mol_spec.get(i, [])) for i, m in enumerate(molecules)}
    rs_scans_per_mol = {m: len(rs_mol_spec.get(i, [])) for i, m in enumerate(molecules)}

    info = {
        "dataset": ds,
        "source": source_name,
        "path": str(spectra_path),
        "n_molecules_target": len(molecules),
        "raw_total_scans_in_file": int(sfr_spec["counts"]["rows"]),
        "raw_scans_for_target_mols": int(len(sdf_raw)),
        "raw_mols_with_ge1_scan": int(sum(1 for c in raw_scans_per_mol.values() if c > 0)),
        "raw_scans_per_mol": _summarize_counts(list(raw_scans_per_mol.values())),
        "raw_adduct_breakdown": dict(sorted(raw_adduct_counts.items())),
        "raw_adduct_to_id_known": int(raw_adduct_to_id_known),
        "raw_adduct_to_id_unknown": int(raw_adduct_to_id_unknown),
        "raw_norm_adduct_in_ADDUCTS": int(raw_norm_in_adducts),
        "raw_norm_adduct_not_in_ADDUCTS": int(raw_norm_not_in_adducts),
        "read_spectra_kept_scans": int(len(sfr_spec["mol"])),
        "read_spectra_mols_with_ge1_scan": int(sum(1 for c in rs_scans_per_mol.values() if c > 0)),
        "read_spectra_scans_per_mol": _summarize_counts(list(rs_scans_per_mol.values())),
        "read_spectra_counts": {k: int(v) for k, v in sfr_spec["counts"].items()},
        "read_spectra_kept_adduct_breakdown": dict(sorted(rs_adduct_counts.items())),
    }
    return info, direct_mol_spec, rs_mol_spec, raw_scans_per_mol, rs_scans_per_mol


def _paired_bootstrap_mrr(
    rr_a: np.ndarray,
    rr_b: np.ndarray,
    *,
    n_draws: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Paired per-molecule RR comparison: `rr_a - rr_b` with 95% bootstrap CI and +wins/-losses/ties."""
    a = np.asarray(rr_a, dtype=np.float64)
    b = np.asarray(rr_b, dtype=np.float64)
    assert len(a) == len(b)
    n = len(a)
    if n == 0:
        return {
            "n": 0,
            "mean_a": 0.0,
            "mean_b": 0.0,
            "diff": 0.0,
            "ci95": [0.0, 0.0],
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "top1_a": 0,
            "top1_b": 0,
            "hit25_a": 0.0,
            "hit25_b": 0.0,
        }
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))
    boot_means = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    wins = int(np.sum(d > 1e-12))
    losses = int(np.sum(d < -1e-12))
    ties = int(n - wins - losses)
    return {
        "n": int(n),
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "diff": round(float(np.mean(d)), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "top1_a": int(np.sum(a >= 1.0 - 1e-12)),
        "top1_b": int(np.sum(b >= 1.0 - 1e-12)),
        "hit25_a": round(float(np.mean(a > 0.0)), 6),
        "hit25_b": round(float(np.mean(b > 0.0)), 6),
    }


def _score_diff_stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Compare two aligned float64 score vectors (finite overlap only)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    fin_x = np.isfinite(x)
    fin_y = np.isfinite(y)
    both = fin_x & fin_y
    n_both = int(both.sum())
    out: dict[str, Any] = {
        "n_total": int(len(x)),
        "n_finite_a": int(fin_x.sum()),
        "n_finite_b": int(fin_y.sum()),
        "n_finite_both": n_both,
    }
    if n_both == 0:
        out.update({
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "rmse": None,
            "pearson_r": None,
            "spearman_r": None,
        })
        return out
    diff = x[both] - y[both]
    out["max_abs_diff"] = round(float(np.max(np.abs(diff))), 6)
    out["mean_abs_diff"] = round(float(np.mean(np.abs(diff))), 6)
    out["rmse"] = round(float(np.sqrt(np.mean(diff * diff))), 6)
    if n_both >= 3 and np.std(x[both]) > 1e-12 and np.std(y[both]) > 1e-12:
        out["pearson_r"] = round(float(pearsonr(x[both], y[both]).statistic), 6)
        out["spearman_r"] = round(float(spearmanr(x[both], y[both]).statistic), 6)
    else:
        out["pearson_r"] = None
        out["spearman_r"] = None
    return out


def _standalone_h12_rr(
    z_h2: np.ndarray,
    z_h1: np.ndarray,
    mol_short: np.ndarray,
    is_ans_short: np.ndarray,
    n_mol: int,
    *,
    h1_frac: float = T33_H1_FRAC,
) -> tuple[np.ndarray, np.ndarray]:
    """Standalone H12 (shortlist-only) RR@25 and 1-based answer rank per molecule."""
    z_blend = (1.0 - h1_frac) * np.nan_to_num(z_h2, nan=0.0) + h1_frac * np.nan_to_num(z_h1, nan=0.0)
    rr = np.zeros(n_mol, dtype=np.float64)
    place = np.zeros(n_mol, dtype=np.int64)
    order = np.argsort(mol_short, kind="mergesort")
    ms = mol_short[order]
    starts = np.searchsorted(ms, np.arange(n_mol))
    ends = np.r_[starts[1:], len(ms)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b <= a:
            continue
        idx = order[a:b]
        ans_local = np.flatnonzero(is_ans_short[idx])
        if len(ans_local) == 0:
            continue
        sc = z_blend[idx]
        if not np.any(sc != 0.0):
            # Unscored molecule (all zeros): cannot rank meaningfully -> rr=0, place=0
            continue
        rk = np.argsort(-sc, kind="mergesort")
        best_p = min(int(np.flatnonzero(rk == al)[0]) + 1 for al in ans_local)
        place[mi] = best_p
        rr[mi] = (1.0 / best_p) if best_p <= 25 else 0.0
    return rr, place


def main() -> None:
    t_start = time.time()
    _log("=== Astra CPU-Only Dev-Score Provenance Audit (T07/T33 W13-C1) ===")

    # 1. Load dev04_cube strictly (0 CASMI reads, 0 sealed_1_3 reads)
    _, molecules_all, base_all, channels_all = DC.load_cube()
    DC.assert_no_casmi(molecules_all["dataset"].unique().tolist())
    DC.assert_no_casmi(base_all["dataset"].unique().tolist())

    # Strictly filter to dev folds 0-4 and target datasets (0 external_check rows)
    ext_rows_dropped = int((~molecules_all["fold"].astype(str).isin(DEV_FOLDS)).sum())
    mols_dev = molecules_all[
        molecules_all["fold"].astype(str).isin(DEV_FOLDS)
        & molecules_all["dataset"].astype(str).isin(TARGET_DATASETS)
    ].copy().reset_index(drop=True)
    assert set(mols_dev["fold"].astype(str).unique()).issubset(DEV_FOLDS)
    allowed_pairs = set(zip(mols_dev["dataset"].astype(str), mols_dev["molecule_id"].astype(str)))

    # Keep only target datasets & dev folds in cube tables for fast, leak-proof evaluation
    keep_base_mask = np.array(
        [
            (str(d), str(m)) in allowed_pairs
            for d, m in zip(base_all["dataset"].astype(str), base_all["molecule_id"].astype(str))
        ],
        dtype=bool,
    )
    keep_idx = np.flatnonzero(keep_base_mask)
    base_dev = base_all.iloc[keep_idx].reset_index(drop=True)
    channels_dev = {k: df.iloc[keep_idx].reset_index(drop=True) for k, df in channels_all.items()}

    for ds in TARGET_DATASETS:
        assert_no_casmi_dataset(ds)

    with open(EVAL_INDEX_JSON, encoding="utf-8") as fh:
        eval_idx = json.load(fh)

    # Load cached T07 scores (Arm 0) strictly for target dev04 molecules
    cached_df = pq.read_table(
        CACHED_T07_PQ,
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
    ).to_pandas()
    DC.assert_no_casmi(cached_df["dataset"].unique().tolist())
    cached_map: dict[str, dict[tuple[str, str, int], tuple[float, float]]] = {}
    for ds in TARGET_DATASETS:
        sub_c = cached_df[cached_df["dataset"].astype(str) == ds]
        ds_mids = set(mols_dev[mols_dev["dataset"].astype(str) == ds]["molecule_id"].astype(str))
        sub_c = sub_c[sub_c["molecule_id"].astype(str).isin(ds_mids)]
        cached_map[ds] = {
            (str(m), str(k), int(r)): (float(h2), float(h1))
            for m, k, r, h2, h1 in zip(
                sub_c["molecule_id"], sub_c["key"], sub_c["orig_row"], sub_c["h2"], sub_c["h1_bce"]
            )
        }

    ann_keys = _load_annotated_keys()

    # 2. Provenance counts + prepare spectra for all arms
    t_prov0 = time.time()
    provenance_report: dict[str, Any] = {
        "timsbench_parity_view_notice": (
            "evaluation_runs/timsbench_plant_standards/up_to_3_spectra/spectra/spectra.parquet "
            "contains documented conditional adducts and is used SOLELY as a parity view against "
            "dev04_cube (whereas raw queries/up_to_16_spectra.parquet has 73 unlabeled scans all "
            "filtered out by isomer_rank.stage.read_spectra)."
        ),
        "datasets": {},
    }
    spectra_store: dict[str, dict[str, dict[int, list[dict[str, Any]]]]] = {}
    scans_count_store: dict[str, dict[str, dict[str, int]]] = {}
    mols_by_ds: dict[str, list[str]] = {}

    for ds in TARGET_DATASETS:
        sub_b = base_dev[base_dev["dataset"].astype(str) == ds]
        mols_sorted = sorted(sub_b["molecule_id"].astype(str).unique().tolist())
        mols_by_ds[ds] = mols_sorted

        up16_path = Path(eval_idx["datasets"][ds]["dir"]) / "queries" / "up_to_16_spectra.parquet"
        up3_path = DC._spectra_parquet_for(ds)

        prov_up16, dir_up16, rs_up16, raw_cnt_up16, rs_cnt_up16 = _provenance_for_source(
            ds, "raw_up_to_16", up16_path, mols_sorted
        )
        prov_up3, dir_up3, rs_up3, raw_cnt_up3, rs_cnt_up3 = _provenance_for_source(
            ds, "cube_up_to_3", up3_path, mols_sorted
        )
        provenance_report["datasets"][ds] = {
            "n_dev04_molecules": len(mols_sorted),
            "raw_up_to_16": prov_up16,
            "cube_up_to_3": prov_up3,
        }
        spectra_store[ds] = {
            "up16_direct": dir_up16,
            "up16_read_spectra": rs_up16,
            "up3_read_spectra": rs_up3,
            "up3_direct": dir_up3,
        }
        scans_count_store[ds] = {
            "up16_raw": raw_cnt_up16,
            "up16_read_spectra": rs_cnt_up16,
            "up3_raw": raw_cnt_up3,
            "up3_read_spectra": rs_cnt_up3,
        }
        _log(
            f"Provenance {ds} (n={len(mols_sorted)}): "
            f"up16 raw={prov_up16['raw_scans_for_target_mols']} -> rs={prov_up16['read_spectra_kept_scans']} | "
            f"up3 raw={prov_up3['raw_scans_for_target_mols']} -> rs={prov_up3['read_spectra_kept_scans']}"
        )
    t_prov = round(time.time() - t_prov0, 2)

    # 3. Factorial Decomposition: score all arms with frozen W13-C1 v2 checkpoint on CPU (2 threads)
    t_score0 = time.time()
    scorer = SubformulaRankerScorer(
        CKPT_PATH, device="cpu", use_amp=False, mol_batch_size=256, spec_batch_size=128
    )

    arm_names = (
        "arm0_cached_t07_up16_direct",
        "arm1_replay_up16_read_spectra",
        "arm2_replay_up3_cube_read_spectra",
        "arm3a_replay_up3_cube_direct_ima_on",
        "arm3b_replay_up3_cube_read_spectra_ima_off",
    )
    # arm_scores[arm][ds] -> dict[(mid, key, orig_row)] = (h2, h1_bce)
    arm_scores: dict[str, dict[str, dict[tuple[str, str, int], tuple[float, float]]]] = {
        a: {} for a in arm_names
    }
    arm_arrays: dict[str, dict[str, dict[str, np.ndarray]]] = {a: {} for a in arm_names}
    live_repro_check: dict[str, Any] = {}
    factorial_score_parity: dict[str, Any] = {}
    standalone_h12_report: dict[str, Any] = {}

    for ds in TARGET_DATASETS:
        sub_b = base_dev[base_dev["dataset"].astype(str) == ds].reset_index(drop=True)
        mols = mols_by_ds[ds]
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub_b["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        n_mol = len(mols)
        sl_idx = shortlist_indices(len(sub_b), {"candidates": sub_b})

        mol_short = mol_arr[sl_idx]
        mids_sl = sub_b["molecule_id"].astype(str).to_numpy()[sl_idx]
        keys_sl = sub_b["key"].astype(str).to_numpy()[sl_idx]
        rows_sl = sub_b["orig_row"].to_numpy(dtype=np.int64)[sl_idx]
        smiles_sl = [str(s or "") for s in sub_b["smiles"].to_numpy()[sl_idx].tolist()]
        is_ans_sl = sub_b["is_answer"].to_numpy(dtype=bool)[sl_idx]

        # Arm 0: loaded directly from cached T07 parquet
        ds_c = cached_map[ds]
        h2_a0 = np.full(len(sl_idx), np.nan, dtype=np.float64)
        h1_a0 = np.full(len(sl_idx), np.nan, dtype=np.float64)
        for j in range(len(sl_idx)):
            hit = ds_c.get((mids_sl[j], keys_sl[j], int(rows_sl[j])))
            if hit is not None:
                h2_a0[j], h1_a0[j] = hit
        zh2_a0 = shortlist_zscore(h2_a0, mol_short, n_mol)
        zh1_a0 = shortlist_zscore(h1_a0, mol_short, n_mol)
        arm_arrays["arm0_cached_t07_up16_direct"][ds] = {
            "h2": h2_a0, "h1_bce": h1_a0, "z_h2": zh2_a0, "z_h1_bce": zh1_a0,
        }
        arm_scores["arm0_cached_t07_up16_direct"][ds] = ds_c

        # Live repro parity check (10 enveda mols, 5 timsbench mols) vs cached Arm 0
        repro_n = 10 if ds == "enveda_natural_products" else 5
        repro_mids = mols[:repro_n]
        repro_mi_set = set(range(repro_n))
        repro_mask = np.isin(mol_short, list(repro_mi_set))
        repro_sub_spec = {mi: spectra_store[ds]["up16_direct"].get(mi, []) for mi in range(repro_n)}
        repro_raw = scorer.score_shortlist(
            mol_short=mol_short[repro_mask],
            smiles_short=[smiles_sl[j] for j in np.flatnonzero(repro_mask)],
            mol_spectra=repro_sub_spec,
            n_mol=repro_n,
            per_candidate_formula=True,
            infer_missing_adduct=True,
        )
        live_repro_check[ds] = {
            "n_mols": repro_n,
            "molecule_ids": repro_mids,
            "n_shortlist_rows": int(repro_mask.sum()),
            "h2": _score_diff_stats(repro_raw["h2"], h2_a0[repro_mask]),
            "h1_bce": _score_diff_stats(repro_raw["h1_bce"], h1_a0[repro_mask]),
            "z_h2": _score_diff_stats(repro_raw["z_h2"], zh2_a0[repro_mask]),
            "z_h1_bce": _score_diff_stats(repro_raw["z_h1_bce"], zh1_a0[repro_mask]),
        }
        _log(
            f"Live repro parity {ds} ({repro_n} mols): "
            f"max|dh2|={live_repro_check[ds]['h2']['max_abs_diff']}, "
            f"max|dh1|={live_repro_check[ds]['h1_bce']['max_abs_diff']}"
        )

        # Score Arms 1, 2, 3a, 3b on the exact same shortlist
        arm_configs = [
            ("arm1_replay_up16_read_spectra", "up16_read_spectra", True),
            ("arm2_replay_up3_cube_read_spectra", "up3_read_spectra", True),
            ("arm3a_replay_up3_cube_direct_ima_on", "up3_direct", True),
            ("arm3b_replay_up3_cube_read_spectra_ima_off", "up3_read_spectra", False),
        ]
        for arm_name, spec_key, ima_flag in arm_configs:
            t_a = time.time()
            raw = scorer.score_shortlist(
                mol_short=mol_short,
                smiles_short=smiles_sl,
                mol_spectra=spectra_store[ds][spec_key],
                n_mol=n_mol,
                per_candidate_formula=True,
                infer_missing_adduct=ima_flag,
            )
            arm_arrays[arm_name][ds] = {
                "h2": np.asarray(raw["h2"], dtype=np.float64),
                "h1_bce": np.asarray(raw["h1_bce"], dtype=np.float64),
                "z_h2": np.asarray(raw["z_h2"], dtype=np.float64),
                "z_h1_bce": np.asarray(raw["z_h1_bce"], dtype=np.float64),
            }
            arm_scores[arm_name][ds] = {
                (mids_sl[j], keys_sl[j], int(rows_sl[j])): (float(raw["h2"][j]), float(raw["h1_bce"][j]))
                for j in range(len(sl_idx))
            }
            n_fin = int(np.isfinite(raw["h2"]).sum())
            _log(
                f"Scored {ds} {arm_name}: {n_fin:,}/{len(sl_idx):,} finite rows in {time.time() - t_a:.1f} s"
            )

        # Score-level pairwise parity between arms
        pairs_to_compare = [
            ("arm2_vs_arm0_total_mismatch", "arm2_replay_up3_cube_read_spectra", "arm0_cached_t07_up16_direct"),
            ("arm1_vs_arm0_adduct_filter_at_up16", "arm1_replay_up16_read_spectra", "arm0_cached_t07_up16_direct"),
            ("arm2_vs_arm1_scan_count_up3_vs_up16", "arm2_replay_up3_cube_read_spectra", "arm1_replay_up16_read_spectra"),
            ("arm3a_vs_arm2_up3_direct_vs_rs", "arm3a_replay_up3_cube_direct_ima_on", "arm2_replay_up3_cube_read_spectra"),
            ("arm3b_vs_arm2_up3_rs_ima_off_vs_on", "arm3b_replay_up3_cube_read_spectra_ima_off", "arm2_replay_up3_cube_read_spectra"),
        ]
        ds_parity: dict[str, Any] = {}
        for label, a_k, b_k in pairs_to_compare:
            ds_parity[label] = {
                ch: _score_diff_stats(arm_arrays[a_k][ds][ch], arm_arrays[b_k][ds][ch])
                for ch in ("h2", "h1_bce", "z_h2", "z_h1_bce")
            }
        factorial_score_parity[ds] = ds_parity

        # Standalone H12 MRR@25 (shortlist-only) for every arm + paired comparisons
        h12_rr_by_arm: dict[str, np.ndarray] = {}
        for arm_name in arm_names:
            rr_h12, _ = _standalone_h12_rr(
                arm_arrays[arm_name][ds]["z_h2"],
                arm_arrays[arm_name][ds]["z_h1_bce"],
                mol_short,
                is_ans_sl,
                n_mol,
                h1_frac=T33_H1_FRAC,
            )
            h12_rr_by_arm[arm_name] = rr_h12
        standalone_h12_report[ds] = {
            "mrr25_by_arm": {a: round(float(np.mean(h12_rr_by_arm[a])), 6) for a in arm_names},
            "paired_arm2_vs_arm0": _paired_bootstrap_mrr(
                h12_rr_by_arm["arm2_replay_up3_cube_read_spectra"],
                h12_rr_by_arm["arm0_cached_t07_up16_direct"],
            ),
            "paired_arm1_vs_arm0": _paired_bootstrap_mrr(
                h12_rr_by_arm["arm1_replay_up16_read_spectra"],
                h12_rr_by_arm["arm0_cached_t07_up16_direct"],
            ),
            "paired_arm2_vs_arm1": _paired_bootstrap_mrr(
                h12_rr_by_arm["arm2_replay_up3_cube_read_spectra"],
                h12_rr_by_arm["arm1_replay_up16_read_spectra"],
            ),
        }
    t_score = round(time.time() - t_score0, 2)

    # 4. Full-Stack Paired Per-Molecule Evaluation on `dev04_cube` (noref + twins)
    t_eval0 = time.time()
    spec = judge.preset_arrangement("wave_d_s4_t1a")
    blend_audit_records: list[dict[str, Any]] = []
    mol_meta_info: dict[tuple[str, str], dict[str, Any]] = {}

    def _make_hook(
        arm_name: str | None,
        *,
        cond_mode: str,
        w_base: float,
        w_pub: float,
        h1_frac: float,
        record_meta: bool = False,
    ):
        def _hook(ds: str, ctx: dict[str, Any]):
            assert_no_casmi_dataset(ds)
            tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            if arm_name is None or (w_base == 0.0 and (cond_mode == "uniform" or w_pub == 0.0)):
                return tot_base, lib_v, cut_v

            cand = ctx["candidates"]
            sl_idx = shortlist_indices(len(cand), ctx)
            if len(sl_idx) == 0:
                return tot_base, lib_v, cut_v

            mids = cand["molecule_id"].astype(str).to_numpy()
            keys = cand["key"].astype(str).to_numpy()
            rows = cand["orig_row"].to_numpy(dtype=np.int64)
            ds_map = arm_scores[arm_name].get(str(ds), {})

            h2_sl = np.full(len(sl_idx), np.nan, dtype=np.float64)
            h1_sl = np.full(len(sl_idx), np.nan, dtype=np.float64)
            for j, r in enumerate(sl_idx):
                hit = ds_map.get((mids[r], keys[r], int(rows[r])))
                if hit is not None:
                    h2_sl[j], h1_sl[j] = hit

            is_pub_sl = np.array([keys[r] not in ann_keys for r in sl_idx], dtype=bool)
            sp_base_sl = extract_shortlist_spectral_base(tot_base, ctx, sl_idx)
            tot_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0)
            mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
            n_mol = len(ctx["mols"])

            if record_meta:
                order = np.argsort(mol_arr[sl_idx], kind="mergesort")
                ms = mol_arr[sl_idx][order]
                starts = np.searchsorted(ms, np.arange(n_mol))
                ends = np.r_[starts[1:], len(ms)]
                for mi, mid in enumerate(ctx["mols"]):
                    a, b = int(starts[mi]), int(ends[mi])
                    if b <= a:
                        is_t1_pub = False
                        w_used = w_base
                    else:
                        idx_l = order[a:b]
                        sc_m = np.where(np.isfinite(tot_base_sl[idx_l]), tot_base_sl[idx_l], -np.inf)
                        top1 = int(np.argmax(sc_m))
                        is_t1_pub = bool(is_pub_sl[idx_l][top1])
                        w_used = compute_molecule_weight(
                            tot_base_sl[idx_l],
                            is_pub_sl[idx_l],
                            mode=cond_mode,
                            w_base=w_base,
                            w_pub=w_pub,
                        )
                    mol_meta_info[(str(ds), str(mid))] = {
                        "is_top1_pubchem": is_t1_pub,
                        "w_used_t33": float(w_used),
                    }

            sp_new_sl, bstats = apply_conditional_pubchem_blend(
                sp_base_sl,
                h2_sl,
                mol_arr[sl_idx],
                n_mol,
                base_score=tot_base_sl,
                is_pubchem_only=is_pub_sl,
                raw_secondary=h1_sl,
                mode=cond_mode,
                w_base=w_base,
                w_pub=w_pub,
                secondary_frac=h1_frac,
            )
            if float(bstats.get("max_abs_std_ratio_err", 0.0)) > 1e-6:
                raise RuntimeError(f"Variance lock violated: {bstats}")
            blend_audit_records.append({
                "arm": arm_name,
                "dataset": ds,
                "mode": str(ctx.get("mode", "")),
                "cond_mode": cond_mode,
                "w_base": w_base,
                "w_pub": w_pub,
                "mean_std_ratio": float(bstats["mean_std_ratio"]),
                "max_abs_std_ratio_err": float(bstats["max_abs_std_ratio_err"]),
                "molecules_blended": int(bstats["molecules_blended"]),
                "molecules_elevated": int(bstats["molecules_elevated"]),
            })
            tot_new = tot_base.copy()
            tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
            return tot_new, lib_v, cut_v

        return _hook

    def _eval_config(
        arm_name: str | None,
        *,
        cond_mode: str,
        w_base: float,
        w_pub: float,
        h1_frac: float,
        record_meta: bool = False,
    ) -> pd.DataFrame:
        out_df = judge.score_arrangement_on_cube(
            mols_dev,
            base_dev,
            channels_dev,
            spec,
            tier="dev04",
            modes=MODES,
            hook=_make_hook(
                arm_name,
                cond_mode=cond_mode,
                w_base=w_base,
                w_pub=w_pub,
                h1_frac=h1_frac,
                record_meta=record_meta,
            ),
        )
        out_df["dataset"] = mols_dev["dataset"].astype(str).to_numpy()
        out_df["pubchem_only"] = mols_dev["pubchem_only"].to_numpy(dtype=bool)
        return out_df

    # Baseline (w=0)
    df_base = _eval_config(None, cond_mode="uniform", w_base=0.0, w_pub=0.0, h1_frac=T33_H1_FRAC)

    # Frozen T33 conditional weights (mol_top1_pubchem, w_base=0.02, w_pub=0.35, h1_frac=0.25) across all 5 arms
    t33_dfs: dict[str, pd.DataFrame] = {}
    for arm_name in arm_names:
        t33_dfs[arm_name] = _eval_config(
            arm_name,
            cond_mode=T33_COND_MODE,
            w_base=T33_W_BASE,
            w_pub=T33_W_PUB,
            h1_frac=T33_H1_FRAC,
            record_meta=(arm_name == "arm0_cached_t07_up16_direct"),
        )

    # Frozen T07 uniform weights (w=0.015, h1_frac=0.25) across Arm 0, Arm 1, Arm 2
    t07_dfs: dict[str, pd.DataFrame] = {}
    for arm_name in (
        "arm0_cached_t07_up16_direct",
        "arm1_replay_up16_read_spectra",
        "arm2_replay_up3_cube_read_spectra",
    ):
        t07_dfs[arm_name] = _eval_config(
            arm_name,
            cond_mode="uniform",
            w_base=T07_W_UNIFORM,
            w_pub=T07_W_UNIFORM,
            h1_frac=T07_H1_FRAC,
        )

    # Helper to build aligned slices (enveda_0_4, enveda_pubchem_only, timsbench)
    mols_idx = mols_dev.set_index(["dataset", "molecule_id"])

    def _slice_mask(df: pd.DataFrame, slice_name: str) -> np.ndarray:
        ds_arr = df["dataset"].astype(str).to_numpy()
        if slice_name == "enveda_0_4":
            return ds_arr == "enveda_natural_products"
        if slice_name == "enveda_pubchem_only":
            pub = df["pubchem_only"].to_numpy(dtype=bool)
            return (ds_arr == "enveda_natural_products") & pub
        if slice_name == "timsbench":
            return ds_arr == "timsbench_plant_standards"
        raise ValueError(slice_name)

    slices = ("enveda_0_4", "enveda_pubchem_only", "timsbench")

    def _build_paired_table(dfs_by_arm: Mapping[str, pd.DataFrame], comparisons: list[tuple[str, str, str]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for mode in MODES:
            rr_col = f"rr_{mode}"
            out[mode] = {}
            for sl in slices:
                m_mask = _slice_mask(df_base, sl)
                sl_out: dict[str, Any] = {
                    "n": int(m_mask.sum()),
                    "baseline_mrr25": round(float(df_base.loc[m_mask, rr_col].mean()), 6),
                    "arm_mrr25": {
                        a: round(float(df_a.loc[m_mask, rr_col].mean()), 6)
                        for a, df_a in dfs_by_arm.items()
                    },
                    "paired": {},
                }
                for comp_name, a_key, b_key in comparisons:
                    rr_a = (df_base if a_key == "baseline" else dfs_by_arm[a_key]).loc[m_mask, rr_col].to_numpy(dtype=np.float64)
                    rr_b = (df_base if b_key == "baseline" else dfs_by_arm[b_key]).loc[m_mask, rr_col].to_numpy(dtype=np.float64)
                    sl_out["paired"][comp_name] = _paired_bootstrap_mrr(rr_a, rr_b)
                out[mode][sl] = sl_out
        return out

    t33_comparisons = [
        ("arm2_vs_arm0_total_mismatch", "arm2_replay_up3_cube_read_spectra", "arm0_cached_t07_up16_direct"),
        ("arm2_vs_baseline_true_same_input_gain", "arm2_replay_up3_cube_read_spectra", "baseline"),
        ("arm0_vs_baseline_cached_reported_gain", "arm0_cached_t07_up16_direct", "baseline"),
        ("arm1_vs_arm0_adduct_filter_at_up16", "arm1_replay_up16_read_spectra", "arm0_cached_t07_up16_direct"),
        ("arm2_vs_arm1_scan_count_up3_vs_up16", "arm2_replay_up3_cube_read_spectra", "arm1_replay_up16_read_spectra"),
        ("arm1_vs_baseline", "arm1_replay_up16_read_spectra", "baseline"),
        ("arm3a_vs_arm2_up3_direct_vs_rs", "arm3a_replay_up3_cube_direct_ima_on", "arm2_replay_up3_cube_read_spectra"),
        ("arm3b_vs_arm2_up3_rs_ima_off_vs_on", "arm3b_replay_up3_cube_read_spectra_ima_off", "arm2_replay_up3_cube_read_spectra"),
    ]
    t07_comparisons = [
        ("arm2_vs_arm0_total_mismatch", "arm2_replay_up3_cube_read_spectra", "arm0_cached_t07_up16_direct"),
        ("arm2_vs_baseline_true_same_input_gain", "arm2_replay_up3_cube_read_spectra", "baseline"),
        ("arm0_vs_baseline_cached_reported_gain", "arm0_cached_t07_up16_direct", "baseline"),
        ("arm1_vs_arm0_adduct_filter_at_up16", "arm1_replay_up16_read_spectra", "arm0_cached_t07_up16_direct"),
        ("arm2_vs_arm1_scan_count_up3_vs_up16", "arm2_replay_up3_cube_read_spectra", "arm1_replay_up16_read_spectra"),
    ]

    eval_t33 = _build_paired_table(t33_dfs, t33_comparisons)
    eval_t07 = _build_paired_table(t07_dfs, t07_comparisons)

    # 5. List EVERY molecule whose rank changed between Arm 2 and Arm 0 (under frozen T33 weights)
    changed_molecules: dict[str, dict[str, list[dict[str, Any]]]] = {m: {} for m in MODES}
    df_a0 = t33_dfs["arm0_cached_t07_up16_direct"]
    df_a1 = t33_dfs["arm1_replay_up16_read_spectra"]
    df_a2 = t33_dfs["arm2_replay_up3_cube_read_spectra"]

    def _opt_rank(val: Any) -> int | None:
        return None if pd.isna(val) else int(val)

    for mode in MODES:
        pl_col = f"place_{mode}"
        rr_col = f"rr_{mode}"
        for ds in TARGET_DATASETS:
            rows_changed: list[dict[str, Any]] = []
            mask = df_base["dataset"].astype(str).to_numpy() == ds
            idxs = np.flatnonzero(mask)
            for idx in idxs:
                mid = str(df_base.at[idx, "molecule_id"])
                p_base = _opt_rank(df_base.at[idx, pl_col])
                p_a0 = _opt_rank(df_a0.at[idx, pl_col])
                p_a1 = _opt_rank(df_a1.at[idx, pl_col])
                p_a2 = _opt_rank(df_a2.at[idx, pl_col])
                rr_b = float(df_base.at[idx, rr_col])
                rr_0 = float(df_a0.at[idx, rr_col])
                rr_2 = float(df_a2.at[idx, rr_col])
                if p_a2 != p_a0 or abs(rr_2 - rr_0) > 1e-12:
                    mm = mol_meta_info.get((ds, mid), {})
                    rows_changed.append({
                        "molecule_id": mid,
                        "scans_up16_raw": int(scans_count_store[ds]["up16_raw"].get(mid, 0)),
                        "scans_up16_read_spectra": int(scans_count_store[ds]["up16_read_spectra"].get(mid, 0)),
                        "scans_up3_read_spectra": int(scans_count_store[ds]["up3_read_spectra"].get(mid, 0)),
                        "is_top1_pubchem": bool(mm.get("is_top1_pubchem", False)),
                        "is_pubchem_only_truth": bool(mols_idx.at[(ds, mid), "pubchem_only"]),
                        "w_used": float(mm.get("w_used_t33", T33_W_BASE)),
                        "baseline_rank": p_base,
                        "arm0_cached_rank": p_a0,
                        "arm1_up16_rs_rank": p_a1,
                        "arm2_replay_rank": p_a2,
                        "rr_base": round(rr_b, 6),
                        "rr_arm0": round(rr_0, 6),
                        "rr_arm2": round(rr_2, 6),
                        "rr_delta_arm2_vs_arm0": round(rr_2 - rr_0, 6),
                    })
            rows_changed.sort(key=lambda r: (r["rr_delta_arm2_vs_arm0"], r["molecule_id"]))
            changed_molecules[mode][ds] = rows_changed

    # 6. Read-only T08 weight sensitivity curve (w_pub in {0.015, 0.02, 0.05, 0.10, 0.20, 0.35})
    # NO fitting or choosing: purely diagnostic curve comparing Arm 2 vs Arm 0.
    weight_curve: list[dict[str, Any]] = []
    for wp in WEIGHT_CURVE_WPUBS:
        wb = 0.015 if wp <= 0.015 else T33_W_BASE
        df_w_a0 = _eval_config(
            "arm0_cached_t07_up16_direct",
            cond_mode=T33_COND_MODE,
            w_base=wb,
            w_pub=wp,
            h1_frac=T33_H1_FRAC,
        )
        df_w_a2 = _eval_config(
            "arm2_replay_up3_cube_read_spectra",
            cond_mode=T33_COND_MODE,
            w_base=wb,
            w_pub=wp,
            h1_frac=T33_H1_FRAC,
        )
        point: dict[str, Any] = {"w_base": wb, "w_pub": wp, "h1_frac": T33_H1_FRAC, "modes": {}}
        for mode in MODES:
            rr_col = f"rr_{mode}"
            point["modes"][mode] = {}
            for sl in slices:
                m_mask = _slice_mask(df_base, sl)
                rr_b = df_base.loc[m_mask, rr_col].to_numpy(dtype=np.float64)
                rr_0 = df_w_a0.loc[m_mask, rr_col].to_numpy(dtype=np.float64)
                rr_2 = df_w_a2.loc[m_mask, rr_col].to_numpy(dtype=np.float64)
                point["modes"][mode][sl] = {
                    "arm0_vs_base": _paired_bootstrap_mrr(rr_0, rr_b),
                    "arm2_vs_base": _paired_bootstrap_mrr(rr_2, rr_b),
                    "arm2_vs_arm0": _paired_bootstrap_mrr(rr_2, rr_0),
                }
        weight_curve.append(point)

    t_eval = round(time.time() - t_eval0, 2)
    t_total = round(time.time() - t_start, 2)

    max_std_ratio_err = max(
        (r["max_abs_std_ratio_err"] for r in blend_audit_records), default=0.0
    )

    report = {
        "schema_version": "diag_t07_spectra_parity/v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "locks": {
            "compute_units": 0.0,
            "casmi_files_read": 0,
            "sealed_1_3_reads": 0,
            "external_check_rows_evaluated": 0,
            "external_check_rows_excluded_from_cube": ext_rows_dropped,
            "torch_num_threads": int(torch.get_num_threads()),
            "omp_num_threads": int(os.environ["OMP_NUM_THREADS"]),
            "max_abs_std_ratio_err": float(max_std_ratio_err),
            "prior_shrinkage_pct": 0.0,
        },
        "artifacts": {
            "checkpoint": {
                "path": str(CKPT_PATH),
                "sha256": _sha256(CKPT_PATH),
            },
            "cached_t07_scores": {
                "path": str(CACHED_T07_PQ),
                "sha256": _sha256(CACHED_T07_PQ),
            },
        },
        "timings_s": {
            "provenance": t_prov,
            "w13c1_cpu_scoring_all_arms": t_score,
            "dev04_cube_full_stack_eval": t_eval,
            "total": t_total,
        },
        "provenance": provenance_report,
        "live_10mol_repro_parity_vs_cached_arm0": live_repro_check,
        "factorial_score_parity": factorial_score_parity,
        "standalone_h12_mrr25": standalone_h12_report,
        "full_stack_t33_frozen_weights": {
            "weights": {
                "cond_mode": T33_COND_MODE,
                "w_base": T33_W_BASE,
                "w_pub": T33_W_PUB,
                "h1_frac": T33_H1_FRAC,
            },
            "results": eval_t33,
        },
        "full_stack_t07_uniform_frozen_weights": {
            "weights": {
                "cond_mode": "uniform",
                "w_base": T07_W_UNIFORM,
                "w_pub": T07_W_UNIFORM,
                "h1_frac": T07_H1_FRAC,
            },
            "results": eval_t07,
        },
        "changed_molecules_arm2_vs_arm0_t33": changed_molecules,
        "readonly_t08_weight_sensitivity_curve": weight_curve,
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=False)
        fh.write("\n")

    _log(f"Wrote {REPORT_JSON} in {t_total:.2f} s (max_abs_std_ratio_err={max_std_ratio_err:.2e})")

    # Concise stdout summary
    for mode in MODES:
        e_res = eval_t33[mode]["enveda_0_4"]["paired"]
        ep_res = eval_t33[mode]["enveda_pubchem_only"]["paired"]
        t_res = eval_t33[mode]["timsbench"]["paired"]
        _log(
            f"[T33 {mode}] enveda_0_4 (n=168): "
            f"Arm0-Base={e_res['arm0_vs_baseline_cached_reported_gain']['diff']:+.4f} "
            f"| Arm2-Base={e_res['arm2_vs_baseline_true_same_input_gain']['diff']:+.4f} "
            f"| Arm2-Arm0={e_res['arm2_vs_arm0_total_mismatch']['diff']:+.4f} "
            f"(+{e_res['arm2_vs_arm0_total_mismatch']['wins']}/-{e_res['arm2_vs_arm0_total_mismatch']['losses']}) "
            f"| Arm1-Arm0={e_res['arm1_vs_arm0_adduct_filter_at_up16']['diff']:+.4f} "
            f"| Arm2-Arm1={e_res['arm2_vs_arm1_scan_count_up3_vs_up16']['diff']:+.4f}"
        )
        _log(
            f"[T33 {mode}] enveda_pubchem_only (n={eval_t33[mode]['enveda_pubchem_only']['n']}): "
            f"Arm0-Base={ep_res['arm0_vs_baseline_cached_reported_gain']['diff']:+.4f} "
            f"| Arm2-Base={ep_res['arm2_vs_baseline_true_same_input_gain']['diff']:+.4f} "
            f"| Arm2-Arm0={ep_res['arm2_vs_arm0_total_mismatch']['diff']:+.4f} "
            f"(+{ep_res['arm2_vs_arm0_total_mismatch']['wins']}/-{ep_res['arm2_vs_arm0_total_mismatch']['losses']})"
        )
        _log(
            f"[T33 {mode}] timsbench (n=17, parity view): "
            f"Arm0-Base={t_res['arm0_vs_baseline_cached_reported_gain']['diff']:+.4f} "
            f"| Arm2-Base={t_res['arm2_vs_baseline_true_same_input_gain']['diff']:+.4f} "
            f"| Arm2-Arm0={t_res['arm2_vs_arm0_total_mismatch']['diff']:+.4f} "
            f"(+{t_res['arm2_vs_arm0_total_mismatch']['wins']}/-{t_res['arm2_vs_arm0_total_mismatch']['losses']})"
        )


if __name__ == "__main__":
    main()
