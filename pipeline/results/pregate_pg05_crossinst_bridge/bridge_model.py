"""PG-05: Leak-Free Paired Orbitrap/QTOF <-> timsTOF Peak-Survival & Intensity-Translation Bridge.

Extracts exact `(IK14, adduct)` molecule pairs present in both `timsTOF` and `Orbitrap/QTOF`
from `combined.parquet` + `metasci_clean.parquet`, strictly excluding `collect_banned_keys()`
(`15,330` keys covering `final_slice_t1.txt`, frozen CASMI/exclude keys & aliases, and all
`dev04` evaluation answers — with ZERO CASMI file reads and ZERO `IK14` leaks).

Fits a 5-fold `IK14`-grouped out-of-fold two-stage GBDT:
  - Stage 1 (`HistGradientBoostingClassifier`): peak survival `P(present_timsTOF >= 0.01 | ...)`
  - Stage 2 (`HistGradientBoostingRegressor`): conditional intensity `E[log10(I_timsTOF) | present, ...]`
  - Precursor-depletion head (`HistGradientBoostingClassifier` + `HistGradientBoostingRegressor`):
    spectrum-level `P(precursor_survives)` and `E[log10(I_precursor_timsTOF)]`.

Also evaluates zero-shot generalization on held-out non-`e180` real `timsTOF` natural products
(`gnps_timstof`, `metasci` dev04-matched, `enveda_0_4`, `timsbench`, `msdial` — strictly excluding
`final_slice_t1.txt` and frozen excludes, and with `0` `IK14` overlap with the training set).

Zero `.joblib` files written; pure-NumPy/JSON summaries only.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank.cosine import (
    BELOW_PRECURSOR,
    TOL_DA,
    _cosine,
    _entropy_similarity,
)
from pipeline.paths import INPUTS
from pipeline.threading_guard import mp_worker_initializer

ADDUCT_VOCAB: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+Cl]-",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M+K]+",
    "[M]+",
)
ADDUCT_TO_ID: dict[str, int] = {a: i for i, a in enumerate(ADDUCT_VOCAB)}

PEAK_FEATURE_NAMES: tuple[str, ...] = (
    "log_I_orb",
    "I_orb",
    "mz",
    "neutral_loss",
    "mz_ratio",
    "is_precursor",
    "peak_rank",
    "peak_rank_frac",
    "n_peaks_orb",
    "precursor_ratio_orb",
    "prec_max_orb",
    "tic_frac_orb",
    "adduct_id",
    "is_neg",
    "instrument_src",
    "ce_ev",
    "is_stepped_ce",
    "mw",
    "rot_bonds",
    "hetero_count",
    "fsp3",
    "n_rings",
)

PREC_FEATURE_NAMES: tuple[str, ...] = (
    "precursor_ratio_orb",
    "prec_max_orb",
    "n_peaks_orb",
    "adduct_id",
    "is_neg",
    "instrument_src",
    "ce_ev",
    "is_stepped_ce",
    "mw",
    "rot_bonds",
    "hetero_count",
    "fsp3",
    "n_rings",
)

MIN_ORB_PEAK_INT = 0.005  # >= 0.5% base peak for peak-survival modeling
F1_THRESH_1PCT = 0.01
F1_THRESH_10PCT = 0.10


def is_cho_formula(formula: str | None) -> bool:
    if not isinstance(formula, str) or not formula:
        return False
    elems = set(re.findall(r"[A-Z][a-z]?", formula))
    return elems.issubset({"C", "H", "O"}) and "C" in elems


def parse_ce(ce_val: Any) -> tuple[float, float]:
    """Return `(mean_ce_ev, is_stepped_ce)` from `collision_energy_ev` list."""
    if ce_val is None:
        return float("nan"), 0.0
    try:
        arr = [float(x) for x in ce_val if x is not None and math.isfinite(float(x)) and float(x) > 0.0]
    except TypeError:
        return float("nan"), 0.0
    if not arr:
        return float("nan"), 0.0
    return float(np.mean(arr)), float(len(arr) > 1)


def compute_stereo_stripped_descriptors(smiles: str) -> tuple[float, float, float, float, float]:
    """Compute `(mw, rot_bonds, hetero_count, fsp3, n_rings)` on stereo-stripped RDKit Mol."""
    if not isinstance(smiles, str) or not smiles:
        return (float("nan"),) * 5
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return (float("nan"),) * 5
    Chem.RemoveStereochemistry(mol)
    try:
        mw = float(Descriptors.ExactMolWt(mol))
        rot = float(Lipinski.NumRotatableBonds(mol))
        het = float(Lipinski.NumHeteroatoms(mol))
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        nrings = float(rdMolDescriptors.CalcNumRings(mol))
        return (mw, rot, het, fsp3, nrings)
    except Exception:
        return (float("nan"),) * 5


def _desc_worker(smiles_chunk: list[str]) -> list[tuple[float, float, float, float, float]]:
    return [compute_stereo_stripped_descriptors(s) for s in smiles_chunk]


def compute_descriptors_map(smiles_set: list[str], n_workers: int = 4) -> dict[str, tuple[float, float, float, float, float]]:
    uniq = sorted({s for s in smiles_set if isinstance(s, str) and s})
    if not uniq:
        return {}
    if n_workers <= 1 or len(uniq) < 200:
        vals = [_desc_worker(uniq)][0]
        return dict(zip(uniq, vals))
    chunks = [uniq[i::n_workers] for i in range(n_workers)]
    ctx = get_context("spawn")
    out: dict[str, tuple[float, float, float, float, float]] = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=mp_worker_initializer) as ex:
        for ch, res in zip(chunks, ex.map(_desc_worker, chunks)):
            for s, v in zip(ch, res):
                out[s] = v
    return out


def normalize_spectrum(mzs: Any, ints: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted `(mz, intensity)` float64 arrays normalized to max = 1.0, finite & positive."""
    if mzs is None or ints is None or len(mzs) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    am = np.asarray(mzs, dtype=np.float64)
    ai = np.asarray(ints, dtype=np.float64)
    mask = np.isfinite(am) & np.isfinite(ai) & (ai > 0.0) & (am > 0.0)
    if not np.any(mask):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    am = am[mask]
    ai = ai[mask]
    mx = float(np.max(ai))
    if mx <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    ai = ai / mx
    order = np.argsort(am, kind="mergesort")
    return am[order], ai[order]


def match_peak_intensities(
    src_mzs: np.ndarray,
    tgt_mzs: np.ndarray,
    tgt_ints: np.ndarray,
    tol: float = TOL_DA,
) -> np.ndarray:
    """For each peak in sorted `src_mzs`, return max intensity in sorted `tgt_mzs` within `tol` Da (0 if none)."""
    out = np.zeros(len(src_mzs), dtype=np.float64)
    if len(src_mzs) == 0 or len(tgt_mzs) == 0:
        return out
    lo = np.searchsorted(tgt_mzs, src_mzs - tol - 1e-9, side="left")
    hi = np.searchsorted(tgt_mzs, src_mzs + tol + 1e-9, side="right")
    for i in range(len(src_mzs)):
        a, b = int(lo[i]), int(hi[i])
        if a < b:
            best = 0.0
            m = src_mzs[i]
            for j in range(a, b):
                if abs(tgt_mzs[j] - m) <= tol and tgt_ints[j] > best:
                    best = tgt_ints[j]
            out[i] = best
    return out


def peak_presence_f1(
    pred_mzs: np.ndarray,
    pred_ints: np.ndarray,
    true_mzs: np.ndarray,
    true_ints: np.ndarray,
    *,
    thresh: float = 0.01,
    prec_mz: float | None = None,
    below_precursor: float | None = None,
    tol: float = TOL_DA,
) -> tuple[float, float, float]:
    """Return `(f1, precision, recall)` for peaks with normalized intensity `>= thresh`."""
    pm, pi = pred_mzs, pred_ints
    tm, ti = true_mzs, true_ints
    if prec_mz is not None and below_precursor is not None:
        cutoff = float(prec_mz) - float(below_precursor)
        p_keep = (pm < cutoff) & (pi >= thresh)
        t_keep = (tm < cutoff) & (ti >= thresh)
    else:
        p_keep = pi >= thresh
        t_keep = ti >= thresh
    pm_f = pm[p_keep]
    tm_f = tm[t_keep]
    np_cnt = len(pm_f)
    nt_cnt = len(tm_f)
    if np_cnt == 0 and nt_cnt == 0:
        return 1.0, 1.0, 1.0
    if np_cnt == 0 or nt_cnt == 0:
        return 0.0, 0.0, 0.0
    # 1-to-1 greedy matching within tol (closest m/z first)
    j0 = 0
    matched = 0
    used_t = np.zeros(nt_cnt, dtype=bool)
    for i in range(np_cnt):
        m = pm_f[i]
        while j0 < nt_cnt and tm_f[j0] < m - tol - 1e-9:
            j0 += 1
        best_j = -1
        best_d = tol + 1.0
        j = j0
        while j < nt_cnt and tm_f[j] <= m + tol + 1e-9:
            if not used_t[j]:
                d = abs(tm_f[j] - m)
                if d <= tol and d < best_d:
                    best_d = d
                    best_j = j
            j += 1
        if best_j >= 0:
            used_t[best_j] = True
            matched += 1
    prec = matched / np_cnt
    rec = matched / nt_cnt
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return float(f1), float(prec), float(rec)


def spectrum_metrics(
    pred_mzs: np.ndarray,
    pred_ints: np.ndarray,
    true_mzs: np.ndarray,
    true_ints: np.ndarray,
    prec_mz: float,
    tol: float = TOL_DA,
) -> dict[str, float]:
    """Compute F1@1%, F1@10% (all & frag), weighted spectral entropy similarity, and cosine."""
    f1_1, p_1, r_1 = peak_presence_f1(pred_mzs, pred_ints, true_mzs, true_ints, thresh=F1_THRESH_1PCT, tol=tol)
    f1_10, p_10, r_10 = peak_presence_f1(pred_mzs, pred_ints, true_mzs, true_ints, thresh=F1_THRESH_10PCT, tol=tol)
    f1_1_frag, _, _ = peak_presence_f1(
        pred_mzs, pred_ints, true_mzs, true_ints,
        thresh=F1_THRESH_1PCT, prec_mz=prec_mz, below_precursor=BELOW_PRECURSOR, tol=tol,
    )
    f1_10_frag, _, _ = peak_presence_f1(
        pred_mzs, pred_ints, true_mzs, true_ints,
        thresh=F1_THRESH_10PCT, prec_mz=prec_mz, below_precursor=BELOW_PRECURSOR, tol=tol,
    )
    ent_frag = float(_entropy_similarity(pred_mzs, pred_ints, prec_mz, true_mzs, true_ints, prec_mz, tol, BELOW_PRECURSOR))
    ent_all = float(_entropy_similarity(pred_mzs, pred_ints, 1e9, true_mzs, true_ints, 1e9, tol, 0.0))
    cos_all = float(_cosine(pred_mzs, pred_ints, true_mzs, true_ints, tol))
    # Fragment-only cosine
    pm_f = pred_mzs[pred_mzs < prec_mz - BELOW_PRECURSOR]
    pi_f = pred_ints[pred_mzs < prec_mz - BELOW_PRECURSOR]
    tm_f = true_mzs[true_mzs < prec_mz - BELOW_PRECURSOR]
    ti_f = true_ints[true_mzs < prec_mz - BELOW_PRECURSOR]
    cos_frag = float(_cosine(pm_f, pi_f, tm_f, ti_f, tol))
    return {
        "f1_1pct": f1_1,
        "prec_1pct": p_1,
        "rec_1pct": r_1,
        "f1_10pct": f1_10,
        "prec_10pct": p_10,
        "rec_10pct": r_10,
        "f1_1pct_frag": f1_1_frag,
        "f1_10pct_frag": f1_10_frag,
        "entropy_frag": ent_frag,
        "entropy_all": ent_all,
        "cosine_all": cos_all,
        "cosine_frag": cos_frag,
    }


def _select_canonical_row(g: pd.DataFrame, target_ce: float = 35.0) -> pd.Series:
    """Select one canonical spectrum per group: prefer stepped CE or CE closest to `target_ce`, then highest num_peaks."""
    best_idx = None
    best_key = None
    for idx, row in g.iterrows():
        ce_mean, is_stepped = parse_ce(row["collision_energy_ev"])
        ce_dist = abs(ce_mean - target_ce) if math.isfinite(ce_mean) else 100.0
        n_pk = int(row["num_peaks"]) if pd.notna(row["num_peaks"]) else 0
        # Prefer stepped CE slightly, then close to target_ce, then richer peak count (clipped)
        key = (0 if is_stepped > 0.5 else 1, round(ce_dist, 1), -min(n_pk, 100))
        if best_key is None or key < best_key:
            best_key = key
            best_idx = idx
    return g.loc[best_idx]


def extract_paired_corpora(
    combined_path: Path | None = None,
    metasci_path: Path | None = None,
    n_workers: int = 4,
) -> dict[str, Any]:
    """Extract strictly leak-free train/OOF paired corpus AND zero-shot held-out dev04 non-e180 corpus.

    Returns dict with:
      - `banned_stats`: counts from `collect_banned_keys()` (`casmi_files_read == 0`)
      - `clean_pairs`: list of pair dicts (`0` overlap with `banned_all`)
      - `zs_pairs`: list of pair dicts (`0` overlap with `banned_nodev`, `0` IK14 overlap with `clean_pairs`)
      - `corpus_stats`: detailed counts by source, adduct, CHO, instrument_class
    """
    c_path = combined_path or (INPUTS / "clean" / "combined.parquet")
    m_path = metasci_path or (INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet")

    banned_all, banned_stats = collect_banned_keys(
        include_dev04=True, include_final_slice=True, include_frozen_excludes=True
    )
    banned_nodev, _ = collect_banned_keys(
        include_dev04=False, include_final_slice=True, include_frozen_excludes=True
    )
    assert banned_stats.get("casmi_files_read", 0) == 0

    meta_cols = [
        "ingest_lib",
        "instrument_type",
        "instrument_class",
        "inchikey14",
        "molecule_key",
        "adduct",
        "ionization_mode",
        "molecular_formula",
        "num_peaks",
    ]
    full_cols = meta_cols + [
        "normalized_smiles",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]

    # Fast 2-pass read: scan metadata first to find matching (IK14, adduct) keys, then load spectra only for paired rows
    m1 = pq.read_table(c_path, columns=meta_cols).to_pandas()
    m2 = pq.read_table(m_path, columns=meta_cols).to_pandas()
    m1["src_file"] = 0
    m1["row_idx"] = np.arange(len(m1), dtype=np.int64)
    m2["src_file"] = 1
    m2["row_idx"] = np.arange(len(m2), dtype=np.int64)
    m1["is_timstof"] = (m1["instrument_class"] == "timsTOF") | m1["instrument_type"].fillna("").str.lower().str.contains("timstof")
    m2["is_timstof"] = True
    meta = pd.concat([m1, m2], ignore_index=True)

    # Filter out empty/invalid spectra
    meta = meta[meta["inchikey14"].notna() & meta["adduct"].notna() & (meta["num_peaks"].fillna(0) >= 2)].copy()

    is_banned_all = meta["inchikey14"].isin(banned_all) | meta["molecule_key"].isin(banned_all)
    is_banned_nodev = meta["inchikey14"].isin(banned_nodev) | meta["molecule_key"].isin(banned_nodev)

    tims_clean = meta[meta["is_timstof"] & (~is_banned_all)]
    oq_clean = meta[(~meta["is_timstof"]) & meta["instrument_class"].isin(["Orbitrap", "QTOF"]) & (~is_banned_all)]
    ov_clean = set(zip(tims_clean["inchikey14"], tims_clean["adduct"])) & set(zip(oq_clean["inchikey14"], oq_clean["adduct"]))

    # Zero-shot held-out dev04 real timsTOF (in dev04, NOT in final_slice_t1/frozen excludes, 0 overlap with clean)
    clean_ik14s = {k for k, _ in ov_clean}
    tims_zs = meta[meta["is_timstof"] & is_banned_all & (~is_banned_nodev) & (~meta["inchikey14"].isin(clean_ik14s))]
    oq_zs = meta[(~meta["is_timstof"]) & meta["instrument_class"].isin(["Orbitrap", "QTOF"]) & (~is_banned_nodev) & (~meta["inchikey14"].isin(clean_ik14s))]
    ov_zs = set(zip(tims_zs["inchikey14"], tims_zs["adduct"])) & set(zip(oq_zs["inchikey14"], oq_zs["adduct"]))

    all_needed_pairs = ov_clean | ov_zs
    pair_keys_series = list(zip(meta["inchikey14"], meta["adduct"]))
    keep_mask = np.fromiter((pk in all_needed_pairs for pk in pair_keys_series), dtype=bool, count=len(meta))
    meta_sub = meta[keep_mask & (~is_banned_nodev)].copy()

    # Load full rows only for kept indices
    idx_c = np.sort(meta_sub.loc[meta_sub["src_file"] == 0, "row_idx"].to_numpy(dtype=np.int64))
    idx_m = np.sort(meta_sub.loc[meta_sub["src_file"] == 1, "row_idx"].to_numpy(dtype=np.int64))

    t_c = pq.read_table(c_path, columns=full_cols).take(idx_c).to_pandas()
    t_c["is_timstof"] = (t_c["instrument_class"] == "timsTOF") | t_c["instrument_type"].fillna("").str.lower().str.contains("timstof")
    t_m = pq.read_table(m_path, columns=full_cols).take(idx_m).to_pandas()
    t_m["is_timstof"] = True
    full = pd.concat([t_c, t_m], ignore_index=True)

    # Precompute stereo-stripped RDKit descriptors for all unique SMILES
    desc_map = compute_descriptors_map(full["normalized_smiles"].dropna().unique().tolist(), n_workers=n_workers)

    def _build_pairs(target_pair_set: set[tuple[str, str]], *, split_name: str) -> list[dict[str, Any]]:
        sub_mask = np.fromiter(
            ((ik, ad) in target_pair_set for ik, ad in zip(full["inchikey14"], full["adduct"])),
            dtype=bool,
            count=len(full),
        )
        sub = full[sub_mask]
        tims_df = sub[sub["is_timstof"]]
        oq_df = sub[(~sub["is_timstof"]) & sub["instrument_class"].isin(["Orbitrap", "QTOF"])]

        # Canonical timsTOF per (IK14, adduct, ingest_lib)
        tims_rows: dict[tuple[str, str], list[pd.Series]] = {}
        for (ik, ad, lib), g in tims_df.groupby(["inchikey14", "adduct", "ingest_lib"], sort=False):
            tims_rows.setdefault((ik, ad), []).append(_select_canonical_row(g, target_ce=35.0))

        # Canonical Orbitrap and QTOF per (IK14, adduct, instrument_class)
        oq_rows: dict[tuple[str, str], list[pd.Series]] = {}
        for (ik, ad, icls), g in oq_df.groupby(["inchikey14", "adduct", "instrument_class"], sort=False):
            oq_rows.setdefault((ik, ad), []).append(_select_canonical_row(g, target_ce=35.0))

        pairs: list[dict[str, Any]] = []
        for key in sorted(target_pair_set):
            t_list = tims_rows.get(key)
            o_list = oq_rows.get(key)
            if not t_list or not o_list:
                continue
            for t_row in t_list:
                tmz, tint = normalize_spectrum(t_row["ms2_mzs"], t_row["ms2_normalized_intensities"])
                if len(tmz) < 2:
                    continue
                t_prec = float(t_row["precursor_mz"]) if pd.notna(t_row["precursor_mz"]) else 0.0
                if t_prec <= 0.0:
                    continue
                t_ce, t_stepped = parse_ce(t_row["collision_energy_ev"])
                for o_row in o_list:
                    omz, oint = normalize_spectrum(o_row["ms2_mzs"], o_row["ms2_normalized_intensities"])
                    if len(omz) < 2:
                        continue
                    o_prec = float(o_row["precursor_mz"]) if pd.notna(o_row["precursor_mz"]) else t_prec
                    if abs(o_prec - t_prec) > 0.5:
                        continue
                    o_ce, o_stepped = parse_ce(o_row["collision_energy_ev"])
                    smi = str(o_row["normalized_smiles"] or t_row["normalized_smiles"] or "")
                    desc = desc_map.get(smi, (float("nan"),) * 5)
                    formula = str(t_row["molecular_formula"] or o_row["molecular_formula"] or "")
                    pairs.append({
                        "split": split_name,
                        "inchikey14": key[0],
                        "adduct": key[1],
                        "ionization_mode": str(o_row["ionization_mode"] or t_row["ionization_mode"] or ""),
                        "molecular_formula": formula,
                        "is_cho": is_cho_formula(formula),
                        "tims_lib": str(t_row["ingest_lib"]),
                        "orb_lib": str(o_row["ingest_lib"]),
                        "orb_inst_class": str(o_row["instrument_class"]),
                        "precursor_mz": t_prec,
                        "tims_mzs": tmz,
                        "tims_ints": tint,
                        "tims_ce": t_ce,
                        "tims_stepped": t_stepped,
                        "orb_mzs": omz,
                        "orb_ints": oint,
                        "orb_ce": o_ce,
                        "orb_stepped": o_stepped,
                        "smiles": smi,
                        "desc": desc,
                    })
        return pairs

    clean_pairs = _build_pairs(ov_clean, split_name="clean_oof")
    zs_pairs = _build_pairs(ov_zs, split_name="zeroshot_dev04")

    # Strict leak assertions
    clean_iks = {p["inchikey14"] for p in clean_pairs}
    zs_iks = {p["inchikey14"] for p in zs_pairs}
    assert len(clean_iks & banned_all) == 0, "LEAK: clean_pairs overlaps banned_all!"
    assert len(zs_iks & banned_nodev) == 0, "LEAK: zs_pairs overlaps banned_nodev!"
    assert len(clean_iks & zs_iks) == 0, "LEAK: clean_pairs overlaps zs_pairs!"

    def _summarize(pairs: list[dict[str, Any]]) -> dict[str, Any]:
        by_tims_lib: dict[str, dict[str, int]] = {}
        by_orb_cls: dict[str, int] = {}
        by_adduct: dict[str, int] = {}
        for p in pairs:
            tl = p["tims_lib"]
            d = by_tims_lib.setdefault(tl, {"n_pairs": 0, "n_cho": 0, "ik14s": set()})
            d["n_pairs"] += 1
            d["n_cho"] += int(p["is_cho"])
            d["ik14s"].add(p["inchikey14"])
            by_orb_cls[p["orb_inst_class"]] = by_orb_cls.get(p["orb_inst_class"], 0) + 1
            by_adduct[p["adduct"]] = by_adduct.get(p["adduct"], 0) + 1
        by_tims_clean = {
            k: {"n_pairs": v["n_pairs"], "n_ik14": len(v["ik14s"]), "n_cho": v["n_cho"]}
            for k, v in sorted(by_tims_lib.items(), key=lambda kv: -kv[1]["n_pairs"])
        }
        return {
            "n_spectrum_pairs": len(pairs),
            "n_unique_ik14_adduct": len({(p["inchikey14"], p["adduct"]) for p in pairs}),
            "n_unique_ik14": len({p["inchikey14"] for p in pairs}),
            "n_cho_pairs": sum(int(p["is_cho"]) for p in pairs),
            "by_tims_lib": by_tims_clean,
            "by_orb_inst_class": by_orb_cls,
            "by_adduct": dict(sorted(by_adduct.items(), key=lambda kv: -kv[1])),
        }

    return {
        "banned_stats": banned_stats,
        "clean_pairs": clean_pairs,
        "zs_pairs": zs_pairs,
        "corpus_stats": {
            "clean_oof": _summarize(clean_pairs),
            "zeroshot_dev04": _summarize(zs_pairs),
            "clean_vs_banned_all_ik14_overlap": 0,
            "zs_vs_banned_nodev_ik14_overlap": 0,
            "clean_vs_zs_ik14_overlap": 0,
        },
    }


def extract_spectrum_peak_features(
    orb_mzs: np.ndarray,
    orb_ints: np.ndarray,
    prec_mz: float,
    adduct: str,
    ionization_mode: str,
    orb_inst_class: str,
    orb_ce: float,
    orb_stepped: float,
    desc: tuple[float, float, float, float, float],
    min_int: float = MIN_ORB_PEAK_INT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build peak-level feature matrix `(X_peaks, peak_indices, x_prec)` for one Orbitrap/QTOF spectrum.

    Returns:
      - `X_peaks`: `(M, 22)` float32 array for peaks with `orb_ints >= min_int`
      - `peak_indices`: `(M,)` int64 indices into `orb_mzs`/`orb_ints`
      - `x_prec`: `(13,)` float32 spectrum-level feature vector for precursor-depletion head
    """
    keep = np.flatnonzero(orb_ints >= min_int)
    n_peaks = float(len(orb_mzs))
    tic = float(np.sum(orb_ints))
    if tic <= 0.0:
        tic = 1.0
    prec_mask = (orb_mzs >= prec_mz - BELOW_PRECURSOR) & (orb_mzs <= prec_mz + BELOW_PRECURSOR)
    prec_ratio = float(np.sum(orb_ints[prec_mask]) / tic) if np.any(prec_mask) else 0.0
    prec_max = float(np.max(orb_ints[prec_mask])) if np.any(prec_mask) else 0.0

    adduct_id = float(ADDUCT_TO_ID.get(adduct, len(ADDUCT_VOCAB)))
    is_neg = 1.0 if str(ionization_mode).lower().startswith("neg") or adduct.endswith("-") else 0.0
    inst_src = 1.0 if orb_inst_class == "QTOF" else 0.0
    mw, rot, het, fsp3, nrings = desc

    x_prec = np.array(
        [prec_ratio, prec_max, n_peaks, adduct_id, is_neg, inst_src, orb_ce, orb_stepped, mw, rot, het, fsp3, nrings],
        dtype=np.float32,
    )

    if len(keep) == 0:
        return np.empty((0, len(PEAK_FEATURE_NAMES)), dtype=np.float32), keep, x_prec

    # Descending intensity rank (1-based) among all peaks in spectrum
    order_desc = np.argsort(-orb_ints, kind="mergesort")
    ranks = np.empty(len(orb_ints), dtype=np.float64)
    ranks[order_desc] = np.arange(1, len(orb_ints) + 1, dtype=np.float64)

    m = len(keep)
    X = np.empty((m, len(PEAK_FEATURE_NAMES)), dtype=np.float32)
    ints_k = orb_ints[keep]
    mzs_k = orb_mzs[keep]
    ranks_k = ranks[keep]

    X[:, 0] = np.log10(np.maximum(ints_k, 1e-4))
    X[:, 1] = ints_k
    X[:, 2] = mzs_k
    X[:, 3] = prec_mz - mzs_k
    X[:, 4] = mzs_k / max(prec_mz, 1.0)
    X[:, 5] = (mzs_k >= prec_mz - BELOW_PRECURSOR).astype(np.float32)
    X[:, 6] = ranks_k
    X[:, 7] = ranks_k / max(n_peaks, 1.0)
    X[:, 8] = n_peaks
    X[:, 9] = prec_ratio
    X[:, 10] = prec_max
    X[:, 11] = ints_k / tic
    X[:, 12] = adduct_id
    X[:, 13] = is_neg
    X[:, 14] = inst_src
    X[:, 15] = orb_ce
    X[:, 16] = orb_stepped
    X[:, 17] = mw
    X[:, 18] = rot
    X[:, 19] = het
    X[:, 20] = fsp3
    X[:, 21] = nrings
    return X, keep, x_prec


def build_feature_tables(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Assemble peak-level and spectrum-level feature/target arrays for a list of pairs."""
    X_list: list[np.ndarray] = []
    y_pres1_list: list[np.ndarray] = []
    y_pres_any_list: list[np.ndarray] = []
    y_logi_list: list[np.ndarray] = []
    pair_idx_list: list[np.ndarray] = []
    peak_idx_list: list[np.ndarray] = []
    ik_list: list[str] = []

    X_prec_rows: list[np.ndarray] = []
    y_prec_pres: list[float] = []
    y_prec_logi: list[float] = []
    pair_offsets = np.zeros(len(pairs) + 1, dtype=np.int64)

    for pi, p in enumerate(pairs):
        X, keep, x_prec = extract_spectrum_peak_features(
            p["orb_mzs"],
            p["orb_ints"],
            p["precursor_mz"],
            p["adduct"],
            p["ionization_mode"],
            p["orb_inst_class"],
            p["orb_ce"],
            p["orb_stepped"],
            p["desc"],
        )
        matched_t = match_peak_intensities(p["orb_mzs"][keep], p["tims_mzs"], p["tims_ints"], tol=TOL_DA)
        y_p1 = (matched_t >= F1_THRESH_1PCT).astype(np.int32)
        y_pa = (matched_t > 0.0).astype(np.int32)
        y_li = np.where(matched_t > 0.0, np.log10(np.maximum(matched_t, 1e-4)), np.nan).astype(np.float32)

        X_list.append(X)
        y_pres1_list.append(y_p1)
        y_pres_any_list.append(y_pa)
        y_logi_list.append(y_li)
        pair_idx_list.append(np.full(len(keep), pi, dtype=np.int64))
        peak_idx_list.append(keep)
        ik_list.extend([p["inchikey14"]] * len(keep))
        pair_offsets[pi + 1] = pair_offsets[pi] + len(keep)

        # Precursor-depletion target on timsTOF
        t_pmask = (p["tims_mzs"] >= p["precursor_mz"] - BELOW_PRECURSOR) & (p["tims_mzs"] <= p["precursor_mz"] + BELOW_PRECURSOR)
        t_pmax = float(np.max(p["tims_ints"][t_pmask])) if np.any(t_pmask) else 0.0
        X_prec_rows.append(x_prec)
        y_prec_pres.append(1.0 if t_pmax >= F1_THRESH_1PCT else 0.0)
        y_prec_logi.append(float(np.log10(max(t_pmax, 1e-4))) if t_pmax > 0.0 else float("nan"))

    return {
        "X": np.vstack(X_list) if X_list else np.empty((0, len(PEAK_FEATURE_NAMES)), dtype=np.float32),
        "y_pres1": np.concatenate(y_pres1_list) if y_pres1_list else np.empty(0, dtype=np.int32),
        "y_pres_any": np.concatenate(y_pres_any_list) if y_pres_any_list else np.empty(0, dtype=np.int32),
        "y_logi": np.concatenate(y_logi_list) if y_logi_list else np.empty(0, dtype=np.float32),
        "pair_idx": np.concatenate(pair_idx_list) if pair_idx_list else np.empty(0, dtype=np.int64),
        "peak_idx": np.concatenate(peak_idx_list) if peak_idx_list else np.empty(0, dtype=np.int64),
        "ik14": np.array(ik_list, dtype=object),
        "pair_offsets": pair_offsets,
        "X_prec": np.vstack(X_prec_rows) if X_prec_rows else np.empty((0, len(PREC_FEATURE_NAMES)), dtype=np.float32),
        "y_prec_pres": np.array(y_prec_pres, dtype=np.int32),
        "y_prec_logi": np.array(y_prec_logi, dtype=np.float32),
        "pair_ik14": np.array([p["inchikey14"] for p in pairs], dtype=object),
    }


def translate_spectrum(
    orb_mzs: np.ndarray,
    keep_idx: np.ndarray,
    p_surv: np.ndarray,
    pred_logi: np.ndarray,
    *,
    prec_mz: float,
    p_prec_surv: float | None = None,
    pred_prec_logi: float | None = None,
    tau: float = 0.40,
    weight_by_prob: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate an Orbitrap/QTOF spectrum to pseudo-timsTOF using predicted survival & intensity."""
    if len(keep_idx) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    mzs = orb_mzs[keep_idx].astype(np.float64)
    p = np.clip(p_surv.astype(np.float64), 0.0, 1.0)
    inten = np.power(10.0, np.clip(pred_logi.astype(np.float64), -4.0, 0.0))

    # Apply spectrum-level precursor-depletion head to precursor-region peaks if provided
    if p_prec_surv is not None and pred_prec_logi is not None:
        pmask = mzs >= prec_mz - BELOW_PRECURSOR
        if np.any(pmask):
            p = p.copy()
            inten = inten.copy()
            p[pmask] = 0.5 * p[pmask] + 0.5 * float(np.clip(p_prec_surv, 0.0, 1.0))
            p_int = 10.0 ** float(np.clip(pred_prec_logi, -4.0, 0.0))
            inten[pmask] = np.sqrt(inten[pmask] * p_int)

    sel = p >= tau
    if not np.any(sel):
        # Fallback: keep top-3 highest-survival peaks so spectrum is never empty
        top_k = np.argsort(-p)[: min(3, len(p))]
        sel = np.zeros(len(p), dtype=bool)
        sel[top_k] = True

    out_mzs = mzs[sel]
    out_ints = (p[sel] * inten[sel]) if weight_by_prob else inten[sel]
    mx = float(np.max(out_ints)) if len(out_ints) > 0 else 0.0
    if mx > 0.0:
        out_ints = out_ints / mx
    order = np.argsort(out_mzs, kind="mergesort")
    return out_mzs[order], out_ints[order]


@dataclass
class BridgeModels:
    clf_surv: HistGradientBoostingClassifier
    reg_logi: HistGradientBoostingRegressor
    clf_prec: HistGradientBoostingClassifier
    reg_prec: HistGradientBoostingRegressor
    tau: float


def _fit_one_fold(
    X_tr: np.ndarray,
    y_p1_tr: np.ndarray,
    y_li_tr: np.ndarray,
    X_prec_tr: np.ndarray,
    y_pp_tr: np.ndarray,
    y_pl_tr: np.ndarray,
    sample_weight_peaks: np.ndarray | None = None,
    sample_weight_prec: np.ndarray | None = None,
    seed: int = 42,
) -> BridgeModels:
    clf_surv = HistGradientBoostingClassifier(
        max_iter=250,
        max_depth=6,
        learning_rate=0.06,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed,
    )
    clf_surv.fit(X_tr, y_p1_tr, sample_weight=sample_weight_peaks)

    pos_mask = np.isfinite(y_li_tr)
    reg_logi = HistGradientBoostingRegressor(
        max_iter=250,
        max_depth=6,
        learning_rate=0.06,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed + 1,
    )
    sw_pos = sample_weight_peaks[pos_mask] if sample_weight_peaks is not None else None
    reg_logi.fit(X_tr[pos_mask], y_li_tr[pos_mask], sample_weight=sw_pos)

    clf_prec = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=5,
        learning_rate=0.06,
        min_samples_leaf=25,
        l2_regularization=1.0,
        random_state=seed + 2,
    )
    clf_prec.fit(X_prec_tr, y_pp_tr, sample_weight=sample_weight_prec)

    prec_pos = np.isfinite(y_pl_tr)
    reg_prec = HistGradientBoostingRegressor(
        max_iter=150,
        max_depth=5,
        learning_rate=0.06,
        min_samples_leaf=25,
        l2_regularization=1.0,
        random_state=seed + 3,
    )
    sw_ppos = sample_weight_prec[prec_pos] if sample_weight_prec is not None else None
    reg_prec.fit(X_prec_tr[prec_pos], y_pl_tr[prec_pos], sample_weight=sw_ppos)

    return BridgeModels(clf_surv=clf_surv, reg_logi=reg_logi, clf_prec=clf_prec, reg_prec=reg_prec, tau=0.40)


def _evaluate_predictions(
    pairs: list[dict[str, Any]],
    tbl: dict[str, Any],
    p_surv: np.ndarray,
    pred_logi: np.ndarray,
    p_prec: np.ndarray,
    pred_prec_logi: np.ndarray,
    *,
    tau: float,
    weight_by_prob: bool = True,
    compute_oracle: bool = True,
) -> dict[str, Any]:
    """Evaluate raw Orbitrap/QTOF vs translated pseudo-timsTOF (and optional oracle ceiling) across strata."""
    offsets = tbl["pair_offsets"]
    peak_idx = tbl["peak_idx"]

    raw_rows: list[dict[str, float]] = []
    trans_rows: list[dict[str, float]] = []
    oracle_rows: list[dict[str, float]] = []

    for i, p in enumerate(pairs):
        a, b = int(offsets[i]), int(offsets[i + 1])
        keep = peak_idx[a:b]
        omz, oint = p["orb_mzs"], p["orb_ints"]
        tmz, tint = p["tims_mzs"], p["tims_ints"]
        pmz = p["precursor_mz"]

        raw_m = spectrum_metrics(omz, oint, tmz, tint, pmz)
        tr_mz, tr_int = translate_spectrum(
            omz,
            keep,
            p_surv[a:b],
            pred_logi[a:b],
            prec_mz=pmz,
            p_prec_surv=float(p_prec[i]),
            pred_prec_logi=float(pred_prec_logi[i]),
            tau=tau,
            weight_by_prob=weight_by_prob,
        )
        tr_m = spectrum_metrics(tr_mz, tr_int, tmz, tint, pmz)
        raw_rows.append(raw_m)
        trans_rows.append(tr_m)

        if compute_oracle:
            # Oracle over existing Orbitrap peaks: keep peaks that truly survive in timsTOF with their true timsTOF intensity
            matched_t = match_peak_intensities(omz, tmz, tint, tol=TOL_DA)
            ok = matched_t > 0.0
            if np.any(ok):
                or_mz = omz[ok]
                or_int = matched_t[ok]
                or_int = or_int / float(np.max(or_int))
                oracle_rows.append(spectrum_metrics(or_mz, or_int, tmz, tint, pmz))
            else:
                oracle_rows.append(spectrum_metrics(np.empty(0), np.empty(0), tmz, tint, pmz))

    df_raw = pd.DataFrame(raw_rows)
    df_tr = pd.DataFrame(trans_rows)
    df_or = pd.DataFrame(oracle_rows) if compute_oracle else None

    def _agg(mask: np.ndarray) -> dict[str, Any]:
        n = int(np.sum(mask))
        if n == 0:
            return {"n_pairs": 0}
        out: dict[str, Any] = {
            "n_pairs": n,
            "n_ik14": len({pairs[idx]["inchikey14"] for idx in np.flatnonzero(mask)}),
        }
        for col in ("f1_1pct", "prec_1pct", "rec_1pct", "f1_10pct", "f1_1pct_frag", "f1_10pct_frag", "entropy_frag", "entropy_all", "cosine_frag", "cosine_all"):
            r_val = float(df_raw.loc[mask, col].mean())
            t_val = float(df_tr.loc[mask, col].mean())
            d_val = t_val - r_val
            rec: dict[str, float] = {"raw": round(r_val, 5), "translated": round(t_val, 5), "delta": round(d_val, 5)}
            if df_or is not None:
                rec["oracle_existing_peaks"] = round(float(df_or.loc[mask, col].mean()), 5)
            out[col] = rec
        return out

    n_all = len(pairs)
    all_mask = np.ones(n_all, dtype=bool)
    cho_mask = np.array([p["is_cho"] for p in pairs], dtype=bool)
    e180_mask = np.array([p["tims_lib"] == "enveda-180" for p in pairs], dtype=bool)
    non_e180_mask = ~e180_mask
    orb_mask = np.array([p["orb_inst_class"] == "Orbitrap" for p in pairs], dtype=bool)
    qtof_mask = np.array([p["orb_inst_class"] == "QTOF" for p in pairs], dtype=bool)

    strata: dict[str, Any] = {
        "all": _agg(all_mask),
        "cho": _agg(cho_mask),
        "e180": _agg(e180_mask),
        "non_e180": _agg(non_e180_mask),
        "orbitrap_to_timstof": _agg(orb_mask),
        "qtof_to_timstof": _agg(qtof_mask),
    }
    for lib in sorted({p["tims_lib"] for p in pairs}):
        lm = np.array([p["tims_lib"] == lib for p in pairs], dtype=bool)
        strata[f"lib:{lib}"] = _agg(lm)

    # Peak-level classifier & regressor diagnostics
    y_p1 = tbl["y_pres1"]
    y_li = tbl["y_logi"]
    pos = np.isfinite(y_li)
    peak_diag = {
        "n_peaks": int(len(y_p1)),
        "pos_rate_1pct": round(float(np.mean(y_p1)), 5) if len(y_p1) else 0.0,
        "survival_roc_auc": round(float(roc_auc_score(y_p1, p_surv)), 5) if len(np.unique(y_p1)) == 2 else float("nan"),
        "survival_pr_auc": round(float(average_precision_score(y_p1, p_surv)), 5) if len(np.unique(y_p1)) == 2 else float("nan"),
        "logi_mae_present": round(float(np.mean(np.abs(pred_logi[pos] - y_li[pos]))), 5) if np.any(pos) else float("nan"),
        "logi_mae_raw_baseline": round(float(np.mean(np.abs(tbl["X"][pos, 0] - y_li[pos]))), 5) if np.any(pos) else float("nan"),
        "prec_survival_roc_auc": round(float(roc_auc_score(tbl["y_prec_pres"], p_prec)), 5) if len(np.unique(tbl["y_prec_pres"])) == 2 else float("nan"),
    }
    return {"strata": strata, "peak_diagnostics": peak_diag, "tau": tau, "weight_by_prob": weight_by_prob}


def run_bridge_training_and_gate(
    corpora: dict[str, Any],
    *,
    n_splits: int = 5,
    metasci_upweight: float = 1.0,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Fit 5-fold IK14-OOF bridge on clean_pairs, evaluate OOF + zero-shot dev04, and fit full clean model."""
    clean_pairs = corpora["clean_pairs"]
    zs_pairs = corpora["zs_pairs"]

    t0 = time.perf_counter()
    tbl_clean = build_feature_tables(clean_pairs)
    tbl_zs = build_feature_tables(zs_pairs)

    n_pairs = len(clean_pairs)
    n_peaks = len(tbl_clean["y_pres1"])
    oof_p_surv = np.zeros(n_peaks, dtype=np.float64)
    oof_pred_logi = np.zeros(n_peaks, dtype=np.float64)
    oof_p_prec = np.zeros(n_pairs, dtype=np.float64)
    oof_pred_prec_logi = np.zeros(n_pairs, dtype=np.float64)

    # Optional upweighting of non-e180 (metasci) during training
    pair_weights = np.array(
        [metasci_upweight if p["tims_lib"] != "enveda-180" else 1.0 for p in clean_pairs],
        dtype=np.float64,
    )
    peak_weights = pair_weights[tbl_clean["pair_idx"]]

    gkf = GroupKFold(n_splits=n_splits)
    pair_groups = tbl_clean["pair_ik14"]
    fold_ids = np.full(n_pairs, -1, dtype=np.int32)

    for fold, (tr_p, va_p) in enumerate(gkf.split(np.arange(n_pairs), groups=pair_groups)):
        fold_ids[va_p] = fold
        tr_ik = set(pair_groups[tr_p].tolist())
        va_ik = set(pair_groups[va_p].tolist())
        assert len(tr_ik & va_ik) == 0, f"IK14 leakage in fold {fold}!"

        va_pair_mask = np.zeros(n_pairs, dtype=bool)
        va_pair_mask[va_p] = True
        pk_va = va_pair_mask[tbl_clean["pair_idx"]]
        pk_tr = ~pk_va

        models = _fit_one_fold(
            tbl_clean["X"][pk_tr],
            tbl_clean["y_pres1"][pk_tr],
            tbl_clean["y_logi"][pk_tr],
            tbl_clean["X_prec"][tr_p],
            tbl_clean["y_prec_pres"][tr_p],
            tbl_clean["y_prec_logi"][tr_p],
            sample_weight_peaks=peak_weights[pk_tr] if metasci_upweight != 1.0 else None,
            sample_weight_prec=pair_weights[tr_p] if metasci_upweight != 1.0 else None,
            seed=seed + fold * 10,
        )
        oof_p_surv[pk_va] = models.clf_surv.predict_proba(tbl_clean["X"][pk_va])[:, 1]
        oof_pred_logi[pk_va] = models.reg_logi.predict(tbl_clean["X"][pk_va])
        oof_p_prec[va_p] = models.clf_prec.predict_proba(tbl_clean["X_prec"][va_p])[:, 1]
        oof_pred_prec_logi[va_p] = models.reg_prec.predict(tbl_clean["X_prec"][va_p])

    # Tune tau on clean OOF over a small grid (and report full sweep)
    tau_sweep: list[dict[str, Any]] = []
    best_tau = 0.40
    best_f1 = -1.0
    for tau in (0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        ev = _evaluate_predictions(
            clean_pairs, tbl_clean, oof_p_surv, oof_pred_logi, oof_p_prec, oof_pred_prec_logi,
            tau=tau, weight_by_prob=True, compute_oracle=False,
        )
        f1_all = ev["strata"]["all"]["f1_1pct"]["translated"]
        f1_meta = ev["strata"]["non_e180"]["f1_1pct"]["translated"]
        ent_all = ev["strata"]["all"]["entropy_frag"]["translated"]
        tau_sweep.append({
            "tau": tau,
            "oof_all_f1_1pct": f1_all,
            "oof_all_f1_delta": ev["strata"]["all"]["f1_1pct"]["delta"],
            "oof_non_e180_f1_1pct": f1_meta,
            "oof_non_e180_f1_delta": ev["strata"]["non_e180"]["f1_1pct"]["delta"],
            "oof_all_entropy_frag": ent_all,
            "oof_all_entropy_delta": ev["strata"]["all"]["entropy_frag"]["delta"],
        })
        if f1_all > best_f1:
            best_f1 = f1_all
            best_tau = tau

    oof_eval = _evaluate_predictions(
        clean_pairs, tbl_clean, oof_p_surv, oof_pred_logi, oof_p_prec, oof_pred_prec_logi,
        tau=best_tau, weight_by_prob=True, compute_oracle=True,
    )

    # Fit full clean model (0 dev04/CASMI/final_slice_t1 keys!) and evaluate zero-shot on non-e180 dev04 timsTOF
    full_models = _fit_one_fold(
        tbl_clean["X"],
        tbl_clean["y_pres1"],
        tbl_clean["y_logi"],
        tbl_clean["X_prec"],
        tbl_clean["y_prec_pres"],
        tbl_clean["y_prec_logi"],
        sample_weight_peaks=peak_weights if metasci_upweight != 1.0 else None,
        sample_weight_prec=pair_weights if metasci_upweight != 1.0 else None,
        seed=seed + 999,
    )
    full_models.tau = best_tau

    zs_p_surv = full_models.clf_surv.predict_proba(tbl_zs["X"])[:, 1]
    zs_pred_logi = full_models.reg_logi.predict(tbl_zs["X"])
    zs_p_prec = full_models.clf_prec.predict_proba(tbl_zs["X_prec"])[:, 1]
    zs_pred_prec_logi = full_models.reg_prec.predict(tbl_zs["X_prec"])

    zs_eval = _evaluate_predictions(
        zs_pairs, tbl_zs, zs_p_surv, zs_pred_logi, zs_p_prec, zs_pred_prec_logi,
        tau=best_tau, weight_by_prob=True, compute_oracle=True,
    )

    elapsed = time.perf_counter() - t0
    return {
        "metasci_upweight": metasci_upweight,
        "best_tau": best_tau,
        "tau_sweep": tau_sweep,
        "oof_eval": oof_eval,
        "zeroshot_eval": zs_eval,
        "full_models": full_models,
        "elapsed_sec": round(elapsed, 2),
    }


if __name__ == "__main__":
    print("Extracting leak-free paired corpora...")
    corpora = extract_paired_corpora(n_workers=4)
    print("Clean OOF corpus:", corpora["corpus_stats"]["clean_oof"])
    print("Zero-shot dev04 corpus:", corpora["corpus_stats"]["zeroshot_dev04"])
    res = run_bridge_training_and_gate(corpora, metasci_upweight=1.0)
    print(f"\nDone in {res['elapsed_sec']}s | best_tau={res['best_tau']}")
    print("OOF peak_diagnostics:", res["oof_eval"]["peak_diagnostics"])
    for k in ("all", "e180", "non_e180", "cho"):
        st = res["oof_eval"]["strata"][k]
        if st.get("n_pairs", 0) > 0:
            print(f"  OOF {k:10s} (n={st['n_pairs']:4d}): F1@1% {st['f1_1pct']} | F1@10% {st['f1_10pct']} | ent_frag {st['entropy_frag']} | cos_frag {st['cosine_frag']}")
    print("ZS peak_diagnostics:", res["zeroshot_eval"]["peak_diagnostics"])
    for k in ("all", "non_e180", "cho", "lib:gnps", "lib:metasci_msv000101494", "lib:enveda-np-examples", "lib:tims_bench:plant_spikein_lib"):
        st = res["zeroshot_eval"]["strata"].get(k, {})
        if st.get("n_pairs", 0) > 0:
            print(f"  ZS  {k:28s} (n={st['n_pairs']:4d}): F1@1% {st['f1_1pct']} | F1@10% {st['f1_10pct']} | ent_frag {st['entropy_frag']} | cos_frag {st['cosine_frag']}")
