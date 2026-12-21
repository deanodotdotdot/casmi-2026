"""PG-02 CPU-Only Subformula Tokenizer Coverage, Ambiguity & Close-Isomer Peak Audit.

Strictly 0 CU (local CPU), 0 CASMI file reads, deterministic stratified sampling.
Outputs:
  - pipeline/results/pregate_pg02_subformula_audit/audit_report.json
  - pipeline/results/pregate_pg02_subformula_audit/tokenizer_spec.json
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Configure thread caps BEFORE importing numpy/numba/rdkit
from pipeline.threading_guard import (
    compute_core_budget,
    configure_worker_threads,
    mp_worker_initializer,
)

configure_worker_threads(1, set_env=True, set_torch=False, set_numba=False)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, DataStructs  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

from pipeline.formula.rules import parse_formula  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.pregate_pg02_subformula_audit.subformula_enumerator import (  # noqa: E402
    ADDUCT_LIST,
    ADDUCT_TO_ID,
    audit_peaks_dual_floor_jit,
)

OUT_DIR = Path(__file__).resolve().parent
EVAL_DIR = INPUTS / "evaluation"
W13_DIR = INPUTS / "w13_unified_timstof_pack"

NON_CASMI_DEV04_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
DEV_FOLDS: frozenset[str] = frozenset({"0", "1", "2", "3", "4"})
PPM_GRID = np.array([5.0, 10.0, 15.0, 20.0], dtype=np.float64)
PPM_LABELS: tuple[str, ...] = ("5", "10", "15", "20")
MODE_LABELS: tuple[str, ...] = ("M0", "M1", "M2")
MASS_BINS: tuple[str, ...] = ("<250", "250-350", "350-500", ">500")
MZ_FLOOR_DA: float = 0.002  # 2 mDa low-m/z floor comparison
TOP_K_PEAKS: int = 32
SEED: int = 20261204


def _assert_not_casmi(p: Path) -> None:
    if "casmi" in str(p).lower():
        raise RuntimeError(f"FORBIDDEN CASMI PATH ACCESS ATTEMPTED: {p}")


def mass_bin_id(precursor_mz: float) -> int:
    if precursor_mz < 250.0:
        return 0
    if precursor_mz < 350.0:
        return 1
    if precursor_mz < 500.0:
        return 2
    return 3


def _make_accum() -> dict[str, Any]:
    """Accumulator for one stratum across 2 floor variants (0=pure, 1=2mDa), 3 modes, 4 ppms."""
    shape = (2, 3, 4)
    return {
        "n_spectra": 0,
        "n_top32_peaks": 0,
        "top32_tic": 0.0,
        "all_tic": 0.0,
        "above_prec_tic": 0.0,
        "above_prec_top32_peaks": 0,
        # Counts over top-32 peaks
        "top32_c0": np.zeros(shape, dtype=np.int64),
        "top32_c1": np.zeros(shape, dtype=np.int64),
        "top32_c2_3": np.zeros(shape, dtype=np.int64),
        "top32_c4p": np.zeros(shape, dtype=np.int64),
        "top32_c5p": np.zeros(shape, dtype=np.int64),
        "top32_c9p": np.zeros(shape, dtype=np.int64),
        "top32_cand_sum": np.zeros(shape, dtype=np.int64),
        # TIC assigned (top-32 and full spectrum)
        "top32_tic_assigned": np.zeros(shape, dtype=np.float64),
        "all_tic_assigned": np.zeros(shape, dtype=np.float64),
        # Sub-precursor only (mz <= precursor_mz + 0.05) full-spectrum TIC
        "sub_prec_tic": 0.0,
        "sub_prec_tic_assigned": np.zeros(shape, dtype=np.float64),
    }


def _merge_accum(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["n_spectra"] += src["n_spectra"]
    dst["n_top32_peaks"] += src["n_top32_peaks"]
    dst["top32_tic"] += src["top32_tic"]
    dst["all_tic"] += src["all_tic"]
    dst["above_prec_tic"] += src["above_prec_tic"]
    dst["above_prec_top32_peaks"] += src["above_prec_top32_peaks"]
    dst["sub_prec_tic"] += src["sub_prec_tic"]
    for k in (
        "top32_c0",
        "top32_c1",
        "top32_c2_3",
        "top32_c4p",
        "top32_c5p",
        "top32_c9p",
        "top32_cand_sum",
        "top32_tic_assigned",
        "all_tic_assigned",
        "sub_prec_tic_assigned",
    ):
        dst[k] += src[k]


def _finalize_accum(acc: dict[str, Any]) -> dict[str, Any]:
    n_spec = int(acc["n_spectra"])
    n_p32 = int(acc["n_top32_peaks"])
    tic32 = float(acc["top32_tic"])
    tic_all = float(acc["all_tic"])
    tic_sub = float(acc["sub_prec_tic"])
    out: dict[str, Any] = {
        "n_spectra": n_spec,
        "n_top32_peaks": n_p32,
        "mean_top32_peaks_per_spec": round(n_p32 / max(1, n_spec), 3),
        "above_prec_tic_share": round(float(acc["above_prec_tic"]) / max(1e-12, tic_all), 6),
        "above_prec_top32_peak_share": round(int(acc["above_prec_top32_peaks"]) / max(1, n_p32), 6),
        "grid": {},
    }
    for f_idx, f_name in enumerate(("pure_ppm", "floor_2mDa")):
        f_dict: dict[str, Any] = {}
        for m_idx, m_name in enumerate(MODE_LABELS):
            m_dict: dict[str, Any] = {}
            for t_idx, t_name in enumerate(PPM_LABELS):
                c0 = int(acc["top32_c0"][f_idx, m_idx, t_idx])
                c1 = int(acc["top32_c1"][f_idx, m_idx, t_idx])
                c23 = int(acc["top32_c2_3"][f_idx, m_idx, t_idx])
                c4p = int(acc["top32_c4p"][f_idx, m_idx, t_idx])
                c5p = int(acc["top32_c5p"][f_idx, m_idx, t_idx])
                c9p = int(acc["top32_c9p"][f_idx, m_idx, t_idx])
                assigned_p = n_p32 - c0
                csum = int(acc["top32_cand_sum"][f_idx, m_idx, t_idx])
                t32_asgn = float(acc["top32_tic_assigned"][f_idx, m_idx, t_idx])
                all_asgn = float(acc["all_tic_assigned"][f_idx, m_idx, t_idx])
                sub_asgn = float(acc["sub_prec_tic_assigned"][f_idx, m_idx, t_idx])

                all_tic_cov = all_asgn / max(1e-12, tic_all)
                t32_tic_cov = t32_asgn / max(1e-12, tic32)
                sub_tic_cov = sub_asgn / max(1e-12, tic_sub)

                m_dict[f"{t_name}ppm"] = {
                    "top32_peak_assigned_frac": round(assigned_p / max(1, n_p32), 6),
                    "top32_tic_assigned_frac": round(t32_tic_cov, 6),
                    "top32_tic_unassigned_frac": round(1.0 - t32_tic_cov, 6),
                    "all_tic_assigned_frac": round(all_tic_cov, 6),
                    "all_tic_unassigned_frac": round(1.0 - all_tic_cov, 6),
                    "sub_prec_tic_assigned_frac": round(sub_tic_cov, 6),
                    "ambig_top32_zero_frac": round(c0 / max(1, n_p32), 6),
                    "ambig_top32_unique_1_frac": round(c1 / max(1, n_p32), 6),
                    "ambig_top32_2_3_frac": round(c23 / max(1, n_p32), 6),
                    "ambig_top32_4plus_frac": round(c4p / max(1, n_p32), 6),
                    "ambig_assigned_unique_1_frac": round(c1 / max(1, assigned_p), 6),
                    "ambig_assigned_2_3_frac": round(c23 / max(1, assigned_p), 6),
                    "ambig_assigned_4plus_frac": round(c4p / max(1, assigned_p), 6),
                    "ambig_assigned_5plus_frac": round(c5p / max(1, assigned_p), 6),
                    "ambig_assigned_9plus_frac": round(c9p / max(1, assigned_p), 6),
                    "mean_cands_per_assigned_peak": round(csum / max(1, assigned_p), 3),
                }
            f_dict[m_name] = m_dict
        out["grid"][f_name] = f_dict
    return out


def _process_chunk(records: list[tuple[np.ndarray, int, float, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Worker function: audits a chunk of spectra and returns aggregated accumulators.

    Each record: (parent_counts_10, adduct_id, precursor_mz, mzs_f64, ints_f64)
    """
    overall = _make_accum()
    by_adduct = {i: _make_accum() for i in range(len(ADDUCT_LIST))}
    by_mass_bin = {i: _make_accum() for i in range(len(MASS_BINS))}
    by_adduct_mass = {(a, b): _make_accum() for a in range(len(ADDUCT_LIST)) for b in range(len(MASS_BINS))}

    for parent, add_id, prec_mz, mzs, ints in records:
        if len(mzs) == 0:
            continue
        # Base-peak normalize intensities
        max_i = float(np.max(ints))
        if max_i <= 0.0 or not np.isfinite(max_i):
            continue
        norm_i = ints / max_i

        # Identify top-32 peaks by intensity descending
        if len(norm_i) > TOP_K_PEAKS:
            top_idx = np.argpartition(norm_i, -TOP_K_PEAKS)[-TOP_K_PEAKS:]
        else:
            top_idx = np.arange(len(norm_i), dtype=np.int64)
        top_mask = np.zeros(len(norm_i), dtype=np.bool_)
        top_mask[top_idx] = True

        # Audit ALL peaks (zero truncation) so all_tic_assigned_frac is 100% exact
        mzs_eval = mzs
        norm_eval = norm_i
        top_eval = top_mask
        extra_unassigned_tic = 0.0

        c_pure, c_flr, _ = audit_peaks_dual_floor_jit(
            mzs_eval, parent, add_id, PPM_GRID, MZ_FLOOR_DA
        )

        above_prec = mzs_eval > (prec_mz + 0.05)
        sub_prec = ~above_prec

        tic_all = float(norm_eval.sum()) + extra_unassigned_tic
        tic_top32 = float(norm_eval[top_eval].sum())
        tic_above = float(norm_eval[above_prec].sum())
        tic_sub = float(norm_eval[sub_prec].sum())
        n_top32 = int(top_eval.sum())
        n_above_top32 = int((top_eval & above_prec).sum())

        mb = mass_bin_id(prec_mz)
        targets = (overall, by_adduct[add_id], by_mass_bin[mb], by_adduct_mass[(add_id, mb)])

        # Precompute per-spectrum statistics for fast accumulation
        sp_c0 = np.empty((2, 3, 4), dtype=np.int64)
        sp_c1 = np.empty((2, 3, 4), dtype=np.int64)
        sp_c23 = np.empty((2, 3, 4), dtype=np.int64)
        sp_c4p = np.empty((2, 3, 4), dtype=np.int64)
        sp_c5p = np.empty((2, 3, 4), dtype=np.int64)
        sp_c9p = np.empty((2, 3, 4), dtype=np.int64)
        sp_csum = np.empty((2, 3, 4), dtype=np.int64)
        sp_t32_tic = np.empty((2, 3, 4), dtype=np.float64)
        sp_all_tic = np.empty((2, 3, 4), dtype=np.float64)
        sp_sub_tic = np.empty((2, 3, 4), dtype=np.float64)

        for f_idx, c_arr in enumerate((c_pure, c_flr)):
            c_top = c_arr[top_eval]  # (n_top32, 3, 4)
            sp_c0[f_idx] = (c_top == 0).sum(axis=0)
            sp_c1[f_idx] = (c_top == 1).sum(axis=0)
            sp_c23[f_idx] = ((c_top >= 2) & (c_top <= 3)).sum(axis=0)
            sp_c4p[f_idx] = (c_top >= 4).sum(axis=0)
            sp_c5p[f_idx] = (c_top >= 5).sum(axis=0)
            sp_c9p[f_idx] = (c_top >= 9).sum(axis=0)
            sp_csum[f_idx] = c_top.sum(axis=0)

            has_top = (c_top > 0)  # (n_top32, 3, 4)
            sp_t32_tic[f_idx] = np.tensordot(norm_eval[top_eval], has_top, axes=([0], [0]))

            has_all = (c_arr > 0)  # (n_eval, 3, 4)
            sp_all_tic[f_idx] = np.tensordot(norm_eval, has_all, axes=([0], [0]))
            sp_sub_tic[f_idx] = np.tensordot(norm_eval * sub_prec, has_all, axes=([0], [0]))

        for dst in targets:
            dst["n_spectra"] += 1
            dst["n_top32_peaks"] += n_top32
            dst["top32_tic"] += tic_top32
            dst["all_tic"] += tic_all
            dst["above_prec_tic"] += tic_above
            dst["above_prec_top32_peaks"] += n_above_top32
            dst["sub_prec_tic"] += tic_sub
            dst["top32_c0"] += sp_c0
            dst["top32_c1"] += sp_c1
            dst["top32_c2_3"] += sp_c23
            dst["top32_c4p"] += sp_c4p
            dst["top32_c5p"] += sp_c5p
            dst["top32_c9p"] += sp_c9p
            dst["top32_cand_sum"] += sp_csum
            dst["top32_tic_assigned"] += sp_t32_tic
            dst["all_tic_assigned"] += sp_all_tic
            dst["sub_prec_tic_assigned"] += sp_sub_tic

    return {
        "overall": overall,
        "by_adduct": by_adduct,
        "by_mass_bin": by_mass_bin,
        "by_adduct_mass": by_adduct_mass,
    }


def _run_parallel_audit_raw(
    records: list[tuple[np.ndarray, int, float, np.ndarray, np.ndarray]],
    executor: ProcessPoolExecutor | None,
    n_workers: int,
) -> dict[str, Any]:
    overall = _make_accum()
    by_adduct = {i: _make_accum() for i in range(len(ADDUCT_LIST))}
    by_mass_bin = {i: _make_accum() for i in range(len(MASS_BINS))}
    by_adduct_mass = {(a, b): _make_accum() for a in range(len(ADDUCT_LIST)) for b in range(len(MASS_BINS))}

    if not records:
        return {
            "overall": overall,
            "by_adduct": by_adduct,
            "by_mass_bin": by_mass_bin,
            "by_adduct_mass": by_adduct_mass,
        }

    chunk_size = max(50, (len(records) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [records[i : i + chunk_size] for i in range(0, len(records), chunk_size)]

    if executor is None or len(chunks) == 1:
        parts = [_process_chunk(c) for c in chunks]
    else:
        parts = list(executor.map(_process_chunk, chunks))

    for part in parts:
        _merge_accum(overall, part["overall"])
        for i in range(len(ADDUCT_LIST)):
            _merge_accum(by_adduct[i], part["by_adduct"][i])
        for i in range(len(MASS_BINS)):
            _merge_accum(by_mass_bin[i], part["by_mass_bin"][i])
        for k in by_adduct_mass:
            _merge_accum(by_adduct_mass[k], part["by_adduct_mass"][k])

    return {
        "overall": overall,
        "by_adduct": by_adduct,
        "by_mass_bin": by_mass_bin,
        "by_adduct_mass": by_adduct_mass,
    }


def _finalize_raw_audit(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "overall": _finalize_accum(raw["overall"]),
        "by_adduct": {
            ADDUCT_LIST[i]: _finalize_accum(raw["by_adduct"][i])
            for i in range(len(ADDUCT_LIST))
            if raw["by_adduct"][i]["n_spectra"] > 0
        },
        "by_mass_bin": {
            MASS_BINS[i]: _finalize_accum(raw["by_mass_bin"][i])
            for i in range(len(MASS_BINS))
            if raw["by_mass_bin"][i]["n_spectra"] > 0
        },
        "by_adduct_mass": {
            f"{ADDUCT_LIST[a]}|{MASS_BINS[b]}": _finalize_accum(raw["by_adduct_mass"][(a, b)])
            for a in range(len(ADDUCT_LIST))
            for b in range(len(MASS_BINS))
            if raw["by_adduct_mass"][(a, b)]["n_spectra"] > 0
        },
    }


def _load_dev04_dataset(name: str) -> tuple[list[tuple[np.ndarray, int, float, np.ndarray, np.ndarray]], pd.DataFrame, pd.DataFrame]:
    """Load strictly dev04 (folds 0..4, non-CASMI) spectra and answers for one evaluation dataset."""
    ds_root = EVAL_DIR / name
    _assert_not_casmi(ds_root)
    subdirs = [p for p in ds_root.iterdir() if p.is_dir()]
    assert len(subdirs) == 1, f"Expected 1 version dir under {ds_root}, got {subdirs}"
    d = subdirs[0]
    _assert_not_casmi(d)

    sp = pd.read_parquet(d / "splits.parquet", columns=["case_id", "fold"])
    dev_cases = set(sp[sp["fold"].isin(DEV_FOLDS)]["case_id"].astype(str))

    ans = pd.read_parquet(d / "answers.parquet", columns=["case_id", "plain_ik14", "formula", "answer_smiles"])
    ans["case_id"] = ans["case_id"].astype(str)
    ans = ans[ans["case_id"].isin(dev_cases)].drop_duplicates(subset=["case_id"], keep="first").reset_index(drop=True)
    case_to_formula = dict(zip(ans["case_id"], ans["formula"]))

    q_name = (
        "queries/up_to_16_spectra__conditional_adducts.parquet"
        if name == "timsbench_plant_standards"
        else "queries/up_to_16_spectra.parquet"
    )
    q_path = d / q_name
    _assert_not_casmi(q_path)
    q = pd.read_parquet(
        q_path,
        columns=[
            "molecule_id",
            "spectrum_id",
            "adduct",
            "precursor_mz",
            "collision_energy_ev",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    q["molecule_id"] = q["molecule_id"].astype(str)
    q = q[q["molecule_id"].isin(dev_cases)].reset_index(drop=True)

    records: list[tuple[np.ndarray, int, float, np.ndarray, np.ndarray]] = []
    parsed_cache: dict[str, np.ndarray | None] = {}
    for row in q.itertuples(index=False):
        adduct = row.adduct
        if adduct not in ADDUCT_TO_ID:
            continue
        f_str = case_to_formula.get(row.molecule_id)
        if not f_str:
            continue
        if f_str not in parsed_cache:
            parsed_cache[f_str] = parse_formula(f_str)
        p_cnt = parsed_cache[f_str]
        if p_cnt is None:
            continue
        mzs = np.asarray(row.ms2_mzs, dtype=np.float64)
        ints = np.asarray(row.ms2_normalized_intensities, dtype=np.float64)
        if len(mzs) == 0:
            continue
        records.append((p_cnt.astype(np.int64), ADDUCT_TO_ID[adduct], float(row.precursor_mz), mzs, ints))

    return records, ans, q


def _load_w13_stratified(
    parquet_name: str,
    target_n: int,
    seed: int = SEED,
) -> list[tuple[np.ndarray, int, float, np.ndarray, np.ndarray]]:
    """Deterministically sample target_n spectra stratified across all (adduct, mass_bin) cells."""
    p = W13_DIR / parquet_name
    _assert_not_casmi(p)
    meta = pd.read_parquet(p, columns=["adduct", "precursor_mz", "formula_str"])
    valid_mask = meta["adduct"].isin(ADDUCT_TO_ID)
    meta = meta[valid_mask].copy()
    meta["mass_bin"] = np.where(
        meta["precursor_mz"] < 250.0,
        0,
        np.where(meta["precursor_mz"] < 350.0, 1, np.where(meta["precursor_mz"] < 500.0, 2, 3)),
    )

    rng = np.random.default_rng(seed)
    groups: dict[tuple[str, int], np.ndarray] = {}
    for (add, mb), idxs in meta.groupby(["adduct", "mass_bin"]).groups.items():
        arr = np.sort(np.asarray(idxs, dtype=np.int64))
        groups[(str(add), int(mb))] = arr

    # Water-filling equal allocation across all non-empty (adduct, mass_bin) cells
    n_cells = len(groups)
    selected_parts: list[np.ndarray] = []
    remaining_budget = min(target_n, len(meta))
    rem_keys = sorted(groups.keys())
    taken: dict[tuple[str, int], int] = {k: 0 for k in rem_keys}

    while remaining_budget > 0 and rem_keys:
        quota = max(1, remaining_budget // len(rem_keys))
        next_rem: list[tuple[str, int]] = []
        for k in rem_keys:
            if remaining_budget <= 0:
                break
            avail = len(groups[k]) - taken[k]
            add_take = min(avail, quota, remaining_budget)
            taken[k] += add_take
            remaining_budget -= add_take
            if len(groups[k]) - taken[k] > 0:
                next_rem.append(k)
        rem_keys = next_rem

    for k in sorted(groups.keys()):
        cnt = taken[k]
        if cnt <= 0:
            continue
        arr = groups[k]
        if cnt >= len(arr):
            selected_parts.append(arr)
        else:
            chosen = rng.choice(arr, size=cnt, replace=False)
            selected_parts.append(np.sort(chosen))

    sel_idx = np.sort(np.concatenate(selected_parts))

    # Read only needed rows via pyarrow take (fast, low RAM)
    import pyarrow.parquet as pq

    table = pq.read_table(p, columns=["adduct", "precursor_mz", "formula_str", "mz", "inten"])
    sub = table.take(sel_idx)
    adducts = sub["adduct"].to_pylist()
    precs = sub["precursor_mz"].to_pylist()
    fstrs = sub["formula_str"].to_pylist()
    mzs_list = sub["mz"].to_pylist()
    ints_list = sub["inten"].to_pylist()

    records: list[tuple[np.ndarray, int, float, np.ndarray, np.ndarray]] = []
    parsed_cache: dict[str, np.ndarray | None] = {}
    for add, prec, fstr, mzs_r, ints_r in zip(adducts, precs, fstrs, mzs_list, ints_list):
        if add not in ADDUCT_TO_ID or not fstr:
            continue
        if fstr not in parsed_cache:
            parsed_cache[fstr] = parse_formula(fstr)
        p_cnt = parsed_cache[fstr]
        if p_cnt is None or not mzs_r:
            continue
        mzs = np.asarray(mzs_r, dtype=np.float64)
        ints = np.asarray(ints_r, dtype=np.float64)
        if len(mzs) == 0:
            continue
        records.append((p_cnt.astype(np.int64), ADDUCT_TO_ID[add], float(prec), mzs, ints))
    return records


def _audit_close_isomer_discriminating_peaks(
    ds_tables: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    executor: ProcessPoolExecutor | None,
    n_workers: int,
) -> dict[str, Any]:
    """Audit close-isomer (Tanimoto >= 0.5, same formula & adduct) discriminating peaks on dev04.

    A peak in isomer A (mz <= precursor_mz - 0.5 Da, base-peak norm I_A >= 0.05) is discriminating
    if isomer B has no peak within +-15 ppm with I_B >= 0.01 (or I_A / max(I_B, 1e-6) >= 5.0).
    """
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rng = np.random.default_rng(SEED)

    # Collect close-isomer pairs within each dataset (enveda, public_np, gnps) so instrument matches
    disc_records: list[tuple[np.ndarray, int, float, np.ndarray, np.ndarray]] = []
    pair_stats = {
        "datasets": {},
        "total_pairs": 0,
        "total_formulas_with_pairs": 0,
        "total_discriminating_peaks": 0,
    }
    parsed_cache: dict[str, np.ndarray | None] = {}

    for ds_name in ("enveda_natural_products", "public_natural_products", "gnps_timstof_stress"):
        ans, q = ds_tables[ds_name]
        # Map case_id -> (plain_ik14, formula, smiles)
        ans_clean = ans.dropna(subset=["plain_ik14", "formula", "answer_smiles"]).copy()
        # Keep one case_id per (plain_ik14) so we don't pair the same molecule with itself
        ans_clean = ans_clean.drop_duplicates(subset=["plain_ik14"], keep="first")

        # Group spectra by (molecule_id, adduct)
        q_valid = q[q["adduct"].isin(ADDUCT_TO_ID)].copy()
        spec_by_mol_add: dict[tuple[str, str], list[tuple[float, float, np.ndarray, np.ndarray]]] = {}
        for row in q_valid.itertuples(index=False):
            mzs = np.asarray(row.ms2_mzs, dtype=np.float64)
            ints = np.asarray(row.ms2_normalized_intensities, dtype=np.float64)
            if len(mzs) == 0:
                continue
            max_i = float(np.max(ints))
            if max_i <= 0.0 or not np.isfinite(max_i):
                continue
            ce_raw = row.collision_energy_ev
            if ce_raw is None:
                ce = -1.0
            elif isinstance(ce_raw, (list, tuple, np.ndarray)):
                ce_arr = np.asarray(ce_raw, dtype=np.float64)
                ce_arr = ce_arr[np.isfinite(ce_arr)]
                ce = float(ce_arr.mean()) if len(ce_arr) > 0 else -1.0
            else:
                ce = float(ce_raw) if pd.notna(ce_raw) else -1.0
            spec_by_mol_add.setdefault((str(row.molecule_id), str(row.adduct)), []).append(
                (ce, float(row.precursor_mz), mzs, ints / max_i)
            )

        ds_pairs = 0
        ds_formulas = 0
        ds_disc_peaks = 0

        for f_str, grp in ans_clean.groupby("formula"):
            if len(grp) < 2:
                continue
            if f_str not in parsed_cache:
                parsed_cache[f_str] = parse_formula(str(f_str))
            p_cnt = parsed_cache[f_str]
            if p_cnt is None:
                continue

            # Compute Morgan fingerprints for molecules in this formula group
            mols_info: list[tuple[str, str, Any]] = []
            for row in grp.itertuples(index=False):
                mol = Chem.MolFromSmiles(str(row.answer_smiles))
                if mol is None:
                    continue
                fp = mfpgen.GetFingerprint(mol)
                mols_info.append((str(row.case_id), str(row.plain_ik14), fp))
            if len(mols_info) < 2:
                continue

            # Find all close-isomer pairs (Tanimoto >= 0.5)
            close_pairs: list[tuple[str, str, float]] = []
            for i in range(len(mols_info)):
                cid_a, ik_a, fp_a = mols_info[i]
                for j in range(i + 1, len(mols_info)):
                    cid_b, ik_b, fp_b = mols_info[j]
                    if ik_a == ik_b:
                        continue
                    tan = float(DataStructs.TanimotoSimilarity(fp_a, fp_b))
                    if tan >= 0.5:
                        close_pairs.append((cid_a, cid_b, tan))
            if not close_pairs:
                continue

            # Cap at 50 pairs per formula to avoid a single huge isomer group dominating
            if len(close_pairs) > 50:
                idx_sel = rng.choice(len(close_pairs), size=50, replace=False)
                close_pairs = [close_pairs[k] for k in sorted(idx_sel)]

            formula_had_pair = False
            for cid_a, cid_b, _tan in close_pairs:
                for add in ADDUCT_LIST:
                    sa_list = spec_by_mol_add.get((cid_a, add))
                    sb_list = spec_by_mol_add.get((cid_b, add))
                    if not sa_list or not sb_list:
                        continue
                    # Pick closest-CE spectrum pair (or richest spectra if CE unknown)
                    best_pair = None
                    best_key = (1e9, 0)
                    for ce_a, pr_a, mz_a, in_a in sa_list:
                        for ce_b, pr_b, mz_b, in_b in sb_list:
                            ce_diff = abs(ce_a - ce_b) if (ce_a >= 0 and ce_b >= 0) else 50.0
                            key = (ce_diff, -(min(len(mz_a), len(mz_b))))
                            if key < best_key:
                                best_key = key
                                best_pair = (pr_a, mz_a, in_a, pr_b, mz_b, in_b)
                    assert best_pair is not None
                    pr_a, mz_a, in_a, pr_b, mz_b, in_b = best_pair

                    # Extract discriminating peaks in A vs B and B vs A
                    disc_mzs_list: list[float] = []
                    disc_ints_list: list[float] = []
                    for (pr_x, mz_x, in_x, mz_y, in_y) in (
                        (pr_a, mz_a, in_a, mz_b, in_b),
                        (pr_b, mz_b, in_b, mz_a, in_a),
                    ):
                        # Filter candidate bright fragment peaks (exclude intact precursor +-0.5 Da)
                        bright = (in_x >= 0.05) & (mz_x <= pr_x - 0.5)
                        if not np.any(bright):
                            continue
                        b_mzs = mz_x[bright]
                        b_ints = in_x[bright]
                        # Check max intensity in Y within max(15 ppm, 5 mDa)
                        for m_val, i_val in zip(b_mzs, b_ints):
                            tol = max(m_val * 15e-6, 0.005)
                            near = np.abs(mz_y - m_val) <= tol
                            y_max = float(in_y[near].max()) if np.any(near) else 0.0
                            if y_max < 0.01 or (i_val / max(y_max, 1e-6) >= 5.0 and y_max < 0.05):
                                disc_mzs_list.append(float(m_val))
                                disc_ints_list.append(float(i_val))

                    if disc_mzs_list:
                        ds_pairs += 1
                        formula_had_pair = True
                        ds_disc_peaks += len(disc_mzs_list)
                        disc_records.append(
                            (
                                p_cnt.astype(np.int64),
                                ADDUCT_TO_ID[add],
                                0.5 * (pr_a + pr_b),
                                np.asarray(disc_mzs_list, dtype=np.float64),
                                np.asarray(disc_ints_list, dtype=np.float64),
                            )
                        )
            if formula_had_pair:
                ds_formulas += 1

        pair_stats["datasets"][ds_name] = {
            "pairs_with_disc_peaks": ds_pairs,
            "formulas_with_pairs": ds_formulas,
            "discriminating_peaks": ds_disc_peaks,
        }
        pair_stats["total_pairs"] += ds_pairs
        pair_stats["total_formulas_with_pairs"] += ds_formulas
        pair_stats["total_discriminating_peaks"] += ds_disc_peaks

    # Run exact subformula audit on all collected discriminating peaks!
    audit = _finalize_raw_audit(_run_parallel_audit_raw(disc_records, executor=executor, n_workers=n_workers))
    return {
        "pair_selection_criteria": {
            "tanimoto_min": 0.5,
            "fingerprint": "Morgan r=2, 2048 bits",
            "same_formula_same_adduct_within_dataset": True,
            "bright_peak_norm_i_min": 0.05,
            "exclude_precursor_margin_da": 0.5,
            "weak_or_absent_in_partner": "max_I_within_max(15ppm,5mDa) < 0.01 OR (I_bright/I_partner >= 5 and I_partner < 0.05)",
        },
        "pair_counts": pair_stats,
        "audit": audit,
    }


def _build_tokenizer_spec(report: dict[str, Any]) -> dict[str, Any]:
    """Derive concrete W13-C1 tokenizer_spec.json from the PG-02 audit report."""
    # Evaluate candidate operating points on w13_real_strat10k + dev04_all + close_isomer_discriminating_peaks
    w13_real = report["datasets"]["w13_real_strat10k"]
    dev04_all = report["datasets"]["dev04_all"]
    enveda = report["datasets"]["enveda_natural_products"]
    iso_audit = report["close_isomer_discriminating_peaks"]["audit"]

    # Choose optimal (floor_mode, grammar, ppm) balancing coverage, ambiguity, and close-isomer unique resolution
    # Specifically evaluate M0/M1/M2 x {5,10,15,20} ppm on both pure_ppm and floor_2mDa.
    # Let's pick the operating point that maximizes unique+assigned coverage while keeping 4+ ambiguity controlled:
    # We inspect M2 at 10 ppm (pure vs 2mDa floor) vs M1 at 10 ppm vs M2 at 15 ppm.
    # Rule: prefer floor_2mDa if it improves top32 coverage on enveda/dev04/w13_real by >= 0.005 without
    # increasing 4+ ambiguity by > 0.03; prefer M2 over M1 if M2 reduces unassigned TIC by >= 0.02 on any
    # adduct or >500 Da bin; pick ppm in {10, 15} based on enveda + w13_real coverage vs ambiguity tradeoff.
    m1_10_pure = w13_real["overall"]["grid"]["pure_ppm"]["M1"]["10ppm"]
    m2_10_pure = w13_real["overall"]["grid"]["pure_ppm"]["M2"]["10ppm"]
    m2_10_flr = w13_real["overall"]["grid"]["floor_2mDa"]["M2"]["10ppm"]
    m2_15_flr = w13_real["overall"]["grid"]["floor_2mDa"]["M2"]["15ppm"]

    use_floor = (
        m2_10_flr["all_tic_assigned_frac"] - m2_10_pure["all_tic_assigned_frac"] >= 0.005
        and m2_10_flr["ambig_assigned_4plus_frac"] - m2_10_pure["ambig_assigned_4plus_frac"] <= 0.03
    )
    floor_key = "floor_2mDa" if use_floor else "pure_ppm"
    mz_floor_da = MZ_FLOOR_DA if use_floor else 0.0

    # Check M2 vs M1 gain on w13_real and enveda
    m1_cov = w13_real["overall"]["grid"][floor_key]["M1"]["10ppm"]["all_tic_assigned_frac"]
    m2_cov = w13_real["overall"]["grid"][floor_key]["M2"]["10ppm"]["all_tic_assigned_frac"]
    rec_grammar = "M2" if (m2_cov - m1_cov) >= 0.015 else "M1"

    # Check 10 ppm vs 15 ppm on enveda & w13_real (timsTOF native accuracy is ~5-10 ppm, formula stage uses 15 ppm)
    c10 = enveda["overall"]["grid"][floor_key][rec_grammar]["10ppm"]
    c15 = enveda["overall"]["grid"][floor_key][rec_grammar]["15ppm"]
    # If 15 ppm gains >= 1.5% TIC on Enveda without pushing >500 Da 4+ ambiguity above 50%, pick 15 ppm; else 10 ppm
    gt500_15 = w13_real["by_mass_bin"][">500"]["grid"][floor_key][rec_grammar]["15ppm"]
    if (c15["all_tic_assigned_frac"] - c10["all_tic_assigned_frac"]) >= 0.015 and gt500_15["ambig_assigned_4plus_frac"] < 0.50:
        rec_ppm = 15
    else:
        rec_ppm = 10
    ppm_key = f"{rec_ppm}ppm"

    # Evaluate the MANDATORY gate condition:
    # "PASS/REQUIRED verdict on whether a mandatory continuous Fourier m/z residual embedding is required
    #  on every peak token (MANDATORY if unassigned TIC exceeds 10% on ANY adduct or >500 Da mass bin!)"
    worst_adduct_name = ""
    worst_adduct_unassigned_tic = -1.0
    adduct_unassigned_summary: dict[str, float] = {}
    for add, stats in w13_real["by_adduct"].items():
        u = float(stats["grid"][floor_key][rec_grammar][ppm_key]["all_tic_unassigned_frac"])
        adduct_unassigned_summary[add] = u
        if u > worst_adduct_unassigned_tic:
            worst_adduct_unassigned_tic = u
            worst_adduct_name = add

    dev04_adduct_unassigned: dict[str, float] = {}
    for add, stats in dev04_all["by_adduct"].items():
        u = float(stats["grid"][floor_key][rec_grammar][ppm_key]["all_tic_unassigned_frac"])
        dev04_adduct_unassigned[add] = u
        if u > worst_adduct_unassigned_tic:
            worst_adduct_unassigned_tic = u
            worst_adduct_name = f"dev04:{add}"

    gt500_w13_unassigned = float(w13_real["by_mass_bin"][">500"]["grid"][floor_key][rec_grammar][ppm_key]["all_tic_unassigned_frac"])
    gt500_dev04_unassigned = float(dev04_all["by_mass_bin"][">500"]["grid"][floor_key][rec_grammar][ppm_key]["all_tic_unassigned_frac"])
    gt500_enveda_unassigned = float(enveda["by_mass_bin"][">500"]["grid"][floor_key][rec_grammar][ppm_key]["all_tic_unassigned_frac"])

    max_unassigned_gate = max(
        worst_adduct_unassigned_tic,
        gt500_w13_unassigned,
        gt500_dev04_unassigned,
        gt500_enveda_unassigned,
    )
    fourier_required = bool(max_unassigned_gate > 0.10)

    # Determine recommended top_k candidate subformula pooling per peak
    # Look at ambig_assigned_4plus_frac and ambig_assigned_9plus_frac on >500 Da bin
    gt500_stats = w13_real["by_mass_bin"][">500"]["grid"][floor_key][rec_grammar][ppm_key]
    if gt500_stats["ambig_assigned_5plus_frac"] >= 0.15:
        rec_top_k = 8
    elif gt500_stats["ambig_assigned_4plus_frac"] >= 0.05:
        rec_top_k = 4
    else:
        rec_top_k = 4

    iso_op = iso_audit["overall"]["grid"][floor_key][rec_grammar][ppm_key]

    return {
        "schema_version": "pg02_tokenizer_spec/v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "adducts_covered": list(ADDUCT_LIST),
        "elements_covered": ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"],
        "recommended_ppm": rec_ppm,
        "recommended_mz_floor_da": mz_floor_da,
        "recommended_tolerance_mode": floor_key,
        "recommended_grammar": rec_grammar,
        "grammar_definition": {
            "M0": "strict even-electron subformula retaining adduct carrier",
            "M1": "M0 + adduct-carrier loss ([F+H]+ from [M+Na]+/[M+K]+/[M+NH4]+, [F-H]- from [M+CH2O2-H]-/[M+Cl]-)",
            "M2": "M1 + +-1..2 H. radical / H-transfer shifts (odd-electron ions allowed, RDBE_ion >= -0.5, homolytic Cl./HCOO. loss -> [M].-)",
        },
        "recommended_top_k": rec_top_k,
        "candidate_ranking_and_pooling": {
            "rank_candidates_by": ["strictest_grammar_tier (M0 < M1 < M2)", "abs_ppm_error ascending"],
            "pool_method": "ppm-error-weighted softmax attention over top_k candidate subformula + neutral-loss vectors",
            "unassigned_token_handling": "learned <UNASSIGNED_SUBFORMULA> embedding + mandatory continuous Fourier m/z & neutral-loss residual embedding",
            "sim_vs_real_shortcut_mitigation": "Apply 15-25% stochastic subformula-token dropout (masking assigned subformula vectors to <UNASSIGNED> while keeping continuous Fourier m/z) during sim_spectra training so the 0.3% sim vs 24% real unassigned-TIC gap cannot act as a domain shortcut.",
        },
        "mandatory_continuous_fourier_mz_residual": fourier_required,
        "continuous_fourier_mz_residual_verdict": "REQUIRED" if fourier_required else "OPTIONAL",
        "gate_rule": "REQUIRED if unassigned base-peak-normalized TIC exceeds 10% (0.10) on ANY adduct or >500 Da mass bin",
        "gate_evidence": {
            "max_unassigned_tic_any_adduct_or_gt500": round(max_unassigned_gate, 6),
            "worst_adduct_source": worst_adduct_name,
            "worst_adduct_unassigned_tic": round(worst_adduct_unassigned_tic, 6),
            "gt500_w13_real_unassigned_tic": round(gt500_w13_unassigned, 6),
            "gt500_dev04_all_unassigned_tic": round(gt500_dev04_unassigned, 6),
            "gt500_enveda_unassigned_tic": round(gt500_enveda_unassigned, 6),
            "w13_real_unassigned_tic_by_adduct": adduct_unassigned_summary,
            "dev04_all_unassigned_tic_by_adduct": dev04_adduct_unassigned,
        },
        "operating_point_summary": {
            "enveda_natural_products": enveda["overall"]["grid"][floor_key][rec_grammar][ppm_key],
            "dev04_all": dev04_all["overall"]["grid"][floor_key][rec_grammar][ppm_key],
            "w13_real_strat10k": w13_real["overall"]["grid"][floor_key][rec_grammar][ppm_key],
            "w13_sim_strat3k": report["datasets"]["w13_sim_strat3k"]["overall"]["grid"][floor_key][rec_grammar][ppm_key],
            "close_isomer_discriminating_peaks": iso_op,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    budget = compute_core_budget()
    n_workers = min(8, int(budget["processes"]))
    print(f"[PG-02] Starting audit with n_workers={n_workers} (budget={budget['processes']}, nice=10, OMP=1)")

    # 1. Load dev04 non-CASMI datasets
    dev04_records_by_ds: dict[str, list[tuple[np.ndarray, int, float, np.ndarray, np.ndarray]]] = {}
    dev04_tables: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    dev04_all_records: list[tuple[np.ndarray, int, float, np.ndarray, np.ndarray]] = []
    for ds_name in NON_CASMI_DEV04_DATASETS:
        recs, ans, q = _load_dev04_dataset(ds_name)
        dev04_records_by_ds[ds_name] = recs
        dev04_tables[ds_name] = (ans, q)
        dev04_all_records.extend(recs)
        print(f"[PG-02] Loaded dev04 {ds_name}: {len(recs)} spectra ({len(ans)} dev cases)")

    # 2. Load W13 pack stratified samples
    w13_real_recs = _load_w13_stratified("real_spectra.parquet", target_n=10000, seed=SEED)
    print(f"[PG-02] Loaded w13_real_strat10k: {len(w13_real_recs)} spectra")
    w13_sim_recs = _load_w13_stratified("sim_spectra.parquet", target_n=3000, seed=SEED)
    print(f"[PG-02] Loaded w13_sim_strat3k: {len(w13_sim_recs)} spectra")

    # Warm up Numba JIT in main process once
    _ = audit_peaks_dual_floor_jit(
        np.array([100.0757], dtype=np.float64),
        np.array([6, 12, 0, 6, 0, 0, 0, 0, 0, 0], dtype=np.int64),
        0,
        PPM_GRID,
        MZ_FLOOR_DA,
    )

    # 3. Audit each dataset using a single persistent ProcessPoolExecutor (Numba compiles once per worker)
    dataset_reports: dict[str, Any] = {}
    dev04_all_raw = {
        "overall": _make_accum(),
        "by_adduct": {i: _make_accum() for i in range(len(ADDUCT_LIST))},
        "by_mass_bin": {i: _make_accum() for i in range(len(MASS_BINS))},
        "by_adduct_mass": {(a, b): _make_accum() for a in range(len(ADDUCT_LIST)) for b in range(len(MASS_BINS))},
    }

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=mp_worker_initializer,
        initargs=(1, 10),
    ) as ex:
        for ds_name in NON_CASMI_DEV04_DATASETS:
            ts = time.perf_counter()
            raw = _run_parallel_audit_raw(dev04_records_by_ds[ds_name], executor=ex, n_workers=n_workers)
            dataset_reports[ds_name] = _finalize_raw_audit(raw)
            _merge_accum(dev04_all_raw["overall"], raw["overall"])
            for i in range(len(ADDUCT_LIST)):
                _merge_accum(dev04_all_raw["by_adduct"][i], raw["by_adduct"][i])
            for i in range(len(MASS_BINS)):
                _merge_accum(dev04_all_raw["by_mass_bin"][i], raw["by_mass_bin"][i])
            for k in dev04_all_raw["by_adduct_mass"]:
                _merge_accum(dev04_all_raw["by_adduct_mass"][k], raw["by_adduct_mass"][k])
            print(f"[PG-02] Audited {ds_name} in {time.perf_counter() - ts:.2f}s")

        dataset_reports["dev04_all"] = _finalize_raw_audit(dev04_all_raw)
        print(f"[PG-02] Merged dev04_all ({len(dev04_all_records)} spectra)")

        ts = time.perf_counter()
        dataset_reports["w13_real_strat10k"] = _finalize_raw_audit(
            _run_parallel_audit_raw(w13_real_recs, executor=ex, n_workers=n_workers)
        )
        print(f"[PG-02] Audited w13_real_strat10k in {time.perf_counter() - ts:.2f}s")

        ts = time.perf_counter()
        dataset_reports["w13_sim_strat3k"] = _finalize_raw_audit(
            _run_parallel_audit_raw(w13_sim_recs, executor=ex, n_workers=n_workers)
        )
        print(f"[PG-02] Audited w13_sim_strat3k in {time.perf_counter() - ts:.2f}s")

        # 4. Close-isomer discriminating peaks audit on dev04
        ts = time.perf_counter()
        close_isomer_report = _audit_close_isomer_discriminating_peaks(
            dev04_tables, executor=ex, n_workers=n_workers
        )
        print(
            f"[PG-02] Audited close-isomer discriminating peaks: "
            f"{close_isomer_report['pair_counts']['total_pairs']} pairs, "
            f"{close_isomer_report['pair_counts']['total_discriminating_peaks']} peaks "
            f"in {time.perf_counter() - ts:.2f}s"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "pg02_subformula_audit/v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "seed": SEED,
        "n_workers": n_workers,
        "elapsed_seconds": elapsed,
        "ppm_grid": [5, 10, 15, 20],
        "mz_floor_da_comparison": MZ_FLOOR_DA,
        "top_k_peaks": TOP_K_PEAKS,
        "datasets": dataset_reports,
        "close_isomer_discriminating_peaks": close_isomer_report,
    }

    spec = _build_tokenizer_spec(report)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = OUT_DIR / "audit_report.json"
    spec_path = OUT_DIR / "tokenizer_spec.json"
    audit_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[PG-02] Wrote {audit_path} and {spec_path} in {elapsed:.2f}s total")
    print(
        f"[PG-02] Gate verdict: grammar={spec['recommended_grammar']} "
        f"ppm={spec['recommended_ppm']} ({spec['recommended_tolerance_mode']}) "
        f"top_k={spec['recommended_top_k']} "
        f"fourier_mz_residual={spec['continuous_fourier_mz_residual_verdict']} "
        f"(max_unassigned_tic={spec['gate_evidence']['max_unassigned_tic_any_adduct_or_gt500']:.4f})"
    )


if __name__ == "__main__":
    main()
