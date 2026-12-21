"""Priority 3 — Re-opened Idea #60: 0%-FDR LC-RT + IIMN Anchor & Multi-Adduct
Propagation across ALL 27 TIMS-Bench CC-BY-4.0 Study MGFs + Piper (228k) +
W9-G MetaSci (406 gold Bruker timsTOF Pro 2 standards).

Strictly leak-free (ZERO CASMI reads):
  - Excludes ALL 15,330 banned keys from `collect_banned_keys()` (`final_slice_t1.txt` + `dev04` + excludes).
  - Excludes ANY TIMS-Bench or Piper spectrum within 10 ppm AND fragment_cosine >= 0.85
    of ANY `dev04` (both pos & neg) or `data/competition/test.parquet` spectrum.
  - Runs `+7.03 Da` decoy null control across anchor thresholds (`entropy >= 0.85`, `>= 0.80`, `>= 0.75`)
    and deduplicates propagated ions within each `study_id` across `mzmine`/`metaboscape`.
  - Saves clean leak-free propagated pack to `build/w12_timsbench_iimn/iimn_propagated_pack.parquet`.

Usage:
  SWARM_MAX_CORES=4 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
    pipeline/results/track3_w12_timsbench_iimn/run_iimn_timsbench.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MAIN_ROOT = Path("/home/dean/mass-spec")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(threads=1)

from numba import njit
import numpy as np
import pandas as pd

from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import cosine as COS

TIMSBENCH_PQ = ROOT / "build/w12_timsbench_iimn/timsbench_27studies_spectra.parquet"
PIPER_PQ = MAIN_ROOT / "build/track3_timstof_ssl_piper/spectra.parquet"
METASCI_PQ = MAIN_ROOT / "build/track1_w9g_metasci_timstof/metasci_clean.parquet"
OUT_PACK = ROOT / "build/w12_timsbench_iimn/iimn_propagated_pack.parquet"
OUT_AUDIT = ROOT / "pipeline/results/track3_w12_timsbench_iimn/iimn_audit.json"

ADDUCT_OFFSETS: dict[str, float] = {
    "[M+H]+": 1.007276466812,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M-H]-": -1.007276466812,
    "[M-H2O-H]-": -19.017841,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}
POS_ADDUCTS: tuple[str, ...] = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+")
NEG_ADDUCTS: tuple[str, ...] = ("[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-")

DECOY_SHIFT_DA = 7.03
RT_TOL_S = 1.5
ANCHOR_PPM = 5.0
ANCHOR_MIN_PEAKS = 6
OVERLAP_PPM = 10.0
OVERLAP_COS_MIN = 0.85

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def is_cho_formula(formula: str | None) -> bool:
    if not formula or not isinstance(formula, str):
        return False
    elems = {m.group(1) for m in _ELEM_RE.finditer(formula)}
    return bool(elems) and elems.issubset({"C", "H", "O"}) and "C" in elems


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flatten_spectra(mzs_col: Any, ints_col: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(mzs_col)
    offsets = np.zeros(n + 1, dtype=np.int64)
    lens = [len(x) if x is not None else 0 for x in mzs_col]
    np.cumsum(lens, out=offsets[1:])
    total = int(offsets[-1])
    flat_mz = np.empty(total, dtype=np.float64)
    flat_it = np.empty(total, dtype=np.float64)
    for i, (m, it) in enumerate(zip(mzs_col, ints_col)):
        a, b = int(offsets[i]), int(offsets[i + 1])
        if b == a:
            continue
        ma = np.asarray(m, dtype=np.float64)
        ia = np.asarray(it, dtype=np.float64)
        if ma.size > 1 and np.any(ma[1:] < ma[:-1]):
            o = np.argsort(ma, kind="mergesort")
            ma, ia = ma[o], ia[o]
        flat_mz[a:b] = ma
        flat_it[a:b] = ia
    return offsets, flat_mz, flat_it


@njit(cache=False)
def _entropy_and_matches(
    am: np.ndarray, ai: np.ndarray, ap: float,
    bm: np.ndarray, bi: np.ndarray, bp: float,
    tol: float, below_precursor: float,
) -> tuple[float, int]:
    na = COS._prefix_below(am, ap, below_precursor)
    nb = COS._prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0, 0
    am = am[:na]
    bm = bm[:nb]
    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - COS.SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + COS.SLACK:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if n == 0:
        return 0.0, 0
    pa, ok_a = COS._entropy_weights(ai[:na])
    pb, ok_b = COS._entropy_weights(bi[:nb])
    if not ok_a or not ok_b:
        return 0.0, 0
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - COS.SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + COS.SLACK:
            if abs(am[i] - bm[j]) <= tol:
                av, bv = pa[i], pb[j]
                pi[k] = i
                pj[k] = j
                if av > 0.0 and bv > 0.0:
                    ab = av + bv
                    w[k] = ab * np.log(ab) - av * np.log(av) - bv * np.log(bv)
                else:
                    w[k] = 0.0
                k += 1
            j += 1
    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    matched = 0
    for t in range(n):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        if w[p] > 0.0:
            s += w[p]
            matched += 1
    sim = s / COS.LN4
    if sim < 0.0:
        sim = 0.0
    elif sim > 1.0:
        sim = 1.0
    return sim, matched


@njit(cache=False)
def _check_overlap_mask(
    p_pmz: np.ndarray, p_off: np.ndarray, p_mz: np.ndarray, p_it: np.ndarray,
    e_pmz: np.ndarray, e_off: np.ndarray, e_mz: np.ndarray, e_it: np.ndarray,
    ppm_tol: float, cos_min: float, peak_tol: float, below_precursor: float,
) -> np.ndarray:
    n_p = p_pmz.shape[0]
    n_e = e_pmz.shape[0]
    out = np.zeros(n_p, np.bool_)
    if n_e == 0:
        return out
    for i in range(n_p):
        pmz = p_pmz[i]
        dmz = pmz * ppm_tol * 1e-6
        lo = np.searchsorted(e_pmz, pmz - dmz, side="left")
        hi = np.searchsorted(e_pmz, pmz + dmz, side="right")
        if lo >= hi:
            continue
        am = p_mz[p_off[i] : p_off[i + 1]]
        ai = p_it[p_off[i] : p_off[i + 1]]
        for j in range(lo, hi):
            bm = e_mz[e_off[j] : e_off[j + 1]]
            bi = e_it[e_off[j] : e_off[j + 1]]
            if COS._fragment_cosine(am, ai, pmz, bm, bi, e_pmz[j], peak_tol, below_precursor) >= cos_min:
                out[i] = True
                break
    return out


@njit(cache=False)
def _anchor_lock_batch(
    p_pmz: np.ndarray, p_off: np.ndarray, p_mz: np.ndarray, p_it: np.ndarray,
    r_pmz: np.ndarray, r_off: np.ndarray, r_mz: np.ndarray, r_it: np.ndarray,
    r_key_id: np.ndarray, ppm_tol: float, ent_min: float, min_peaks: int,
    peak_tol: float, below_precursor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_p = p_pmz.shape[0]
    best_ref = np.full(n_p, -1, np.int64)
    best_ent = np.zeros(n_p, np.float64)
    best_nm = np.zeros(n_p, np.int32)
    n_keys = np.zeros(n_p, np.int32)
    for i in range(n_p):
        pmz = p_pmz[i]
        dmz = pmz * ppm_tol * 1e-6
        lo = np.searchsorted(r_pmz, pmz - dmz, side="left")
        hi = np.searchsorted(r_pmz, pmz + dmz, side="right")
        if lo >= hi:
            continue
        am = p_mz[p_off[i] : p_off[i + 1]]
        ai = p_it[p_off[i] : p_off[i + 1]]
        if am.shape[0] < min_peaks:
            continue
        b_idx, b_e, b_m = -1, -1.0, 0
        first_key, multi_key = -1, False
        for j in range(lo, hi):
            bm = r_mz[r_off[j] : r_off[j + 1]]
            if bm.shape[0] < min_peaks:
                continue
            bi = r_it[r_off[j] : r_off[j + 1]]
            ent, nm = _entropy_and_matches(am, ai, pmz, bm, bi, r_pmz[j], peak_tol, below_precursor)
            if ent >= ent_min and nm >= min_peaks:
                k_id = r_key_id[j]
                if first_key == -1:
                    first_key = k_id
                elif k_id != first_key:
                    multi_key = True
                if ent > b_e:
                    b_e, b_idx, b_m = ent, j, nm
        if b_idx != -1:
            best_ref[i] = b_idx
            best_ent[i] = b_e
            best_nm[i] = b_m
            n_keys[i] = 2 if multi_key else 1
    return best_ref, best_ent, best_nm, n_keys


def load_eval_overlap_by_polarity() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load dev04 (4 datasets) + competition test.parquet spectra split by polarity ('+' / '-')."""
    buckets: dict[str, tuple[list[float], list[Any], list[Any]]] = {
        "+": ([], [], []),
        "-": ([], [], []),
    }
    eval_root = MAIN_ROOT / "build/evaluation"
    for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress"):
        acq_f = list((eval_root / ds).rglob("acquisitions.parquet"))[0]
        pk_f = list((eval_root / ds).rglob("acquisition_peaks.parquet"))[0]
        m = pd.read_parquet(acq_f, columns=["acquisition_id", "precursor_mz", "polarity"]).merge(
            pd.read_parquet(pk_f, columns=["acquisition_id", "mz", "intensity"]), on="acquisition_id"
        )
        for r in m.itertuples(index=False):
            pol = "-" if str(r.polarity).strip().lower() in ("-", "negative", "neg") else "+"
            buckets[pol][0].append(float(r.precursor_mz))
            buckets[pol][1].append(r.mz)
            buckets[pol][2].append(r.intensity)

    test_pq = MAIN_ROOT / "data/competition/test.parquet"
    if test_pq.exists():
        tdf = pd.read_parquet(test_pq, columns=["precursor_mz", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"])
        for r in tdf.itertuples(index=False):
            pol = "-" if str(r.ionization_mode).strip().lower() in ("-", "negative", "neg") else "+"
            buckets[pol][0].append(float(r.precursor_mz))
            buckets[pol][1].append(r.ms2_mzs)
            buckets[pol][2].append(r.ms2_normalized_intensities)

    out = {}
    for pol, (pmzs, mzs, its) in buckets.items():
        arr = np.asarray(pmzs, dtype=np.float64)
        o = np.argsort(arr, kind="mergesort")
        arr = arr[o]
        off, fmz, fit = flatten_spectra([mzs[i] for i in o], [its[i] for i in o])
        out[pol] = (arr, off, fmz, fit)
    return out


def load_coconut_ik14s(target_ik14s: set[str]) -> set[str]:
    csv_path = MAIN_ROOT / "data/coconut/coconut_csv-10-2026.csv"
    found: set[str] = set()
    if not csv_path.exists() or not target_ik14s:
        return found
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            ik14 = (row.get("standard_inchi_key") or "")[:14]
            if ik14 in target_ik14s:
                found.add(ik14)
    return found


def main() -> None:
    t0 = time.time()
    print("[iimn] Collecting banned keys (zero CASMI reads)...")
    banned, ban_stats = collect_banned_keys(MAIN_ROOT)

    # 1. Load TIMS-Bench 27 studies + Piper (kept & non-overlap) into unified DataFrame
    print("[iimn] Loading TIMS-Bench 27-study parquet & Piper parquet...")
    tb = pd.read_parquet(TIMSBENCH_PQ)
    tb_df = pd.DataFrame({
        "dataset_src": "timsbench_" + tb["study_id"].astype(str),
        "run_group": tb["study_id"].astype(str) + "|" + tb["tool"].astype(str) + "|" + tb["member_name"].astype(str),
        "study_id": tb["study_id"].astype(str),
        "scan": tb["scan"].astype(str),
        "rt_sec": tb["rt_sec"].astype(np.float64),
        "precursor_mz": tb["precursor_mz"].astype(np.float64),
        "polarity": tb["polarity"].astype(str),
        "ce_ev": tb["ce_ev"].astype(np.float64),
        "mz": tb["mz"],
        "inten": tb["inten"],
    })

    pi = pd.read_parquet(
        PIPER_PQ,
        columns=["run", "precursor_id", "rt_s", "precursor_mz", "polarity", "collision_energy_ev", "mz", "intensity", "kept", "excluded_overlap"],
    )
    pi = pi[pi["kept"] & (~pi["excluded_overlap"])].reset_index(drop=True)
    pi_df = pd.DataFrame({
        "dataset_src": "piper_MSV000090327",
        "run_group": "piper|" + pi["run"].astype(str),
        "study_id": "MSV000090327",
        "scan": pi["precursor_id"].astype(str),
        "rt_sec": pi["rt_s"].astype(np.float64),
        "precursor_mz": pi["precursor_mz"].astype(np.float64),
        "polarity": pi["polarity"].astype(str),
        "ce_ev": pi["collision_energy_ev"].astype(np.float64),
        "mz": pi["mz"],
        "inten": pi["intensity"],
    })

    unlab = pd.concat([tb_df, pi_df], ignore_index=True)
    print(f"[iimn] Combined unlabelled real timsTOF: {len(unlab):,} rows (TIMS-Bench={len(tb_df):,}, Piper={len(pi_df):,})")

    # 2. Exclude any spectrum within 10 ppm & cos >= 0.85 of dev04 or test.parquet (per polarity)
    print("[iimn] Checking 10 ppm & cos >= 0.85 overlap against dev04 + test.parquet (pos & neg)...")
    eval_ov = load_eval_overlap_by_polarity()
    ov_mask = np.zeros(len(unlab), dtype=bool)
    for pol in ("+", "-"):
        idx = np.flatnonzero(unlab["polarity"].to_numpy() == pol)
        if len(idx) == 0:
            continue
        sub = unlab.iloc[idx]
        p_pmz = sub["precursor_mz"].to_numpy(dtype=np.float64)
        p_off, p_mz, p_it = flatten_spectra(sub["mz"], sub["inten"])
        e_pmz, e_off, e_mz, e_it = eval_ov[pol]
        m_pol = _check_overlap_mask(
            p_pmz, p_off, p_mz, p_it, e_pmz, e_off, e_mz, e_it,
            OVERLAP_PPM, OVERLAP_COS_MIN, COS.TOL_DA, COS.BELOW_PRECURSOR,
        )
        ov_mask[idx] = m_pol
    n_ov_tb = int(ov_mask[: len(tb_df)].sum())
    n_ov_pi = int(ov_mask[len(tb_df) :].sum())
    print(f"[iimn] Overlap excluded (10 ppm & cos>=0.85): TIMS-Bench={n_ov_tb}, Piper={n_ov_pi}")
    unlab = unlab[~ov_mask].reset_index(drop=True)

    # 3. Load non-e180, non-banned reference spectra (pos & neg) from combined.parquet
    print("[iimn] Loading non-e180 non-banned reference library (pos & neg)...")
    ref_df = pd.read_parquet(
        MAIN_ROOT / "build/clean/combined.parquet",
        columns=[
            "ingest_lib", "molecule_key", "inchikey14", "normalized_smiles",
            "molecular_formula", "ionization_mode", "adduct", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities",
        ],
    )
    ref_nb = ref_df[
        (ref_df["ingest_lib"] != "enveda-180")
        & (~ref_df["molecule_key"].isin(banned))
        & (~ref_df["inchikey14"].isin(banned))
        & ref_df["adduct"].isin(list(ADDUCT_OFFSETS.keys()))
        & ref_df["precursor_mz"].notna()
    ].copy()
    print(f"[iimn] Reference non-e180 non-banned rows: {len(ref_nb):,} ({ref_nb['molecule_key'].nunique():,} unique keys)")

    # 4. Run Anchor Lock at entropy >= 0.75 (covering 0.85, 0.80, 0.75 in one pass!) per polarity
    anchor_rows: list[dict[str, Any]] = []
    for pol, ion_mode_str in (("+", "positive"), ("-", "negative")):
        u_idx = np.flatnonzero(unlab["polarity"].to_numpy() == pol)
        r_pol = ref_nb[ref_nb["ionization_mode"] == ion_mode_str].sort_values("precursor_mz", kind="mergesort").reset_index(drop=True)
        if len(u_idx) == 0 or len(r_pol) == 0:
            continue
        print(f"[iimn] Anchor locking polarity={pol}: {len(u_idx):,} unlabelled vs {len(r_pol):,} ref spectra...")
        u_sub = unlab.iloc[u_idx]
        p_pmz = u_sub["precursor_mz"].to_numpy(dtype=np.float64)
        p_off, p_mz, p_it = flatten_spectra(u_sub["mz"], u_sub["inten"])
        r_pmz = r_pol["precursor_mz"].to_numpy(dtype=np.float64)
        r_off, r_mz, r_it = flatten_spectra(r_pol["ms2_mzs"], r_pol["ms2_normalized_intensities"])
        key_codes, _ = pd.factorize(r_pol["molecule_key"], sort=False)
        best_ref, best_ent, best_nm, n_keys = _anchor_lock_batch(
            p_pmz, p_off, p_mz, p_it, r_pmz, r_off, r_mz, r_it,
            key_codes.astype(np.int64), ANCHOR_PPM, 0.75, ANCHOR_MIN_PEAKS, COS.TOL_DA, COS.BELOW_PRECURSOR,
        )
        hits = np.flatnonzero(best_ref >= 0)
        print(f"  polarity={pol}: {len(hits):,} locked at ent>=0.75 (ent>=0.80: {int((best_ent>=0.80).sum()):,}, ent>=0.85: {int((best_ent>=0.85).sum()):,})")
        for local_i in hits.tolist():
            gi = int(u_idx[local_i])
            ri = int(best_ref[local_i])
            add = str(r_pol.at[ri, "adduct"])
            pmz_v = float(p_pmz[local_i])
            mkey = str(r_pol.at[ri, "molecule_key"])
            ik14 = str(r_pol.at[ri, "inchikey14"] or mkey[:14])
            form = str(r_pol.at[ri, "molecular_formula"] or "")
            smi = str(r_pol.at[ri, "normalized_smiles"] or "")
            anchor_rows.append({
                "unlab_idx": gi,
                "dataset_src": str(unlab.at[gi, "dataset_src"]),
                "study_id": str(unlab.at[gi, "study_id"]),
                "run_group": str(unlab.at[gi, "run_group"]),
                "rt_sec": float(unlab.at[gi, "rt_sec"]),
                "polarity": pol,
                "precursor_mz": pmz_v,
                "molecule_key": mkey,
                "inchikey14": ik14,
                "smiles": smi,
                "formula": form,
                "is_cho": is_cho_formula(form),
                "anchor_adduct": add,
                "neutral_mass": pmz_v - ADDUCT_OFFSETS[add],
                "entropy": float(best_ent[local_i]),
                "matched_peaks": int(best_nm[local_i]),
                "unambiguous_key": int(n_keys[local_i]) == 1,
            })

    anchors_all = pd.DataFrame(anchor_rows)
    coconut_hits = load_coconut_ik14s(set(anchors_all["inchikey14"].tolist())) if len(anchors_all) else set()
    if len(anchors_all):
        anchors_all["in_coconut"] = anchors_all["inchikey14"].isin(coconut_hits)
        anchors_all["is_cho_or_np"] = anchors_all["is_cho"] | anchors_all["in_coconut"]

    # Index unlab by (run_group, polarity) sorted by rt_sec for fast LC-RT propagation
    run_pol_index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    valid_rt = unlab[unlab["rt_sec"].notna()]
    for (rg, pol), g in valid_rt.groupby(["run_group", "polarity"], sort=False):
        rts = g["rt_sec"].to_numpy(dtype=np.float64)
        o = np.argsort(rts, kind="mergesort")
        run_pol_index[(str(rg), str(pol))] = (
            rts[o],
            g["precursor_mz"].to_numpy(dtype=np.float64)[o],
            g.index.to_numpy(dtype=np.int64)[o],
        )

    def evaluate_threshold(
        min_ent: float,
        rt_tol_s: float = RT_TOL_S,
        prop_ppm: float = ANCHOR_PPM,
        collect_pack: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        sub = anchors_all[anchors_all["entropy"] >= min_ent].copy() if len(anchors_all) else anchors_all.copy()
        if len(sub) == 0:
            return {"min_entropy": min_ent, "rt_tol_s": rt_tol_s, "prop_ppm": prop_ppm, "locked_spectra": 0, "locked_unique_ik14": 0, "locked_cho_np_ik14": 0, "fdr_overall": 0.0, "fdr_le_2pct": False}, []

        # Deduplicate anchors per (study_id, molecule_key, anchor_adduct, rt_bin_3s) so mzmine+metaboscape don't double-count
        sub["rt_bin"] = np.where(sub["rt_sec"].notna(), np.round(sub["rt_sec"] / 3.0), -9999).astype(int)
        sub.sort_values("entropy", ascending=False, inplace=True)
        dedup = sub.drop_duplicates(subset=["study_id", "molecule_key", "anchor_adduct", "rt_bin"])

        real_hits_by_add: Counter[str] = Counter()
        decoy_hits_by_add: Counter[str] = Counter()
        prop_unique_specs: set[int] = set()
        anchor_paired_specs: set[int] = set()
        prop_keys: set[str] = set()
        prop_cho_np_keys: set[str] = set()
        pack_rows: list[dict[str, Any]] = []
        seen_pack_keys: set[tuple[str, str, str, int]] = set()

        for row in dedup.itertuples(index=False):
            # Include locked anchor itself in pack
            if collect_pack:
                pk_k = (row.study_id, row.inchikey14, row.anchor_adduct, row.rt_bin)
                if pk_k not in seen_pack_keys:
                    seen_pack_keys.add(pk_k)
                    gi = int(row.unlab_idx)
                    pack_rows.append({
                        "source": f"iimn_anchor_{row.dataset_src}",
                        "is_propagated": False,
                        "unambiguous_key": bool(row.unambiguous_key),
                        "study_id": row.study_id,
                        "smiles": row.smiles,
                        "inchikey14": row.inchikey14,
                        "formula": row.formula,
                        "is_cho": bool(row.is_cho),
                        "in_coconut": bool(row.in_coconut),
                        "adduct": row.anchor_adduct,
                        "polarity": row.polarity,
                        "rt_sec": float(row.rt_sec),
                        "precursor_mz": float(row.precursor_mz),
                        "ce_ev": float(unlab.at[gi, "ce_ev"]),
                        "anchor_entropy": float(row.entropy),
                        "mz": unlab.at[gi, "mz"],
                        "inten": unlab.at[gi, "inten"],
                    })

            if not math.isfinite(row.rt_sec):
                continue
            idx_tup = run_pol_index.get((row.run_group, row.polarity))
            if idx_tup is None:
                continue
            rts, pmzs, gidxs = idx_tup
            lo = int(np.searchsorted(rts, row.rt_sec - rt_tol_s, side="left"))
            hi = int(np.searchsorted(rts, row.rt_sec + rt_tol_s, side="right"))
            if lo >= hi:
                continue
            win_pmz = pmzs[lo:hi]
            win_gidx = gidxs[lo:hi]
            targets = POS_ADDUCTS if row.polarity == "+" else NEG_ADDUCTS
            got_partner = False
            for add in targets:
                if add == row.anchor_adduct:
                    continue
                t_mz = row.neutral_mass + ADDUCT_OFFSETS[add]
                if not (50.0 <= t_mz <= 1450.0):
                    continue
                dmz = t_mz * prop_ppm * 1e-6
                m_real = np.flatnonzero((np.abs(win_pmz - t_mz) <= dmz) & (win_gidx != row.unlab_idx))
                if m_real.size > 0:
                    real_hits_by_add[add] += int(m_real.size)
                    got_partner = True
                    prop_keys.add(row.inchikey14)
                    if row.is_cho_or_np:
                        prop_cho_np_keys.add(row.inchikey14)
                    for loc in m_real:
                        gi = int(win_gidx[loc])
                        prop_unique_specs.add(gi)
                        if collect_pack:
                            pk_k = (row.study_id, row.inchikey14, add, row.rt_bin)
                            if pk_k not in seen_pack_keys:
                                seen_pack_keys.add(pk_k)
                                pack_rows.append({
                                    "source": f"iimn_prop_{row.dataset_src}",
                                    "is_propagated": True,
                                    "unambiguous_key": bool(row.unambiguous_key),
                                    "study_id": row.study_id,
                                    "smiles": row.smiles,
                                    "inchikey14": row.inchikey14,
                                    "formula": row.formula,
                                    "is_cho": bool(row.is_cho),
                                    "in_coconut": bool(row.in_coconut),
                                    "adduct": add,
                                    "polarity": row.polarity,
                                    "rt_sec": float(unlab.at[gi, "rt_sec"]),
                                    "precursor_mz": float(unlab.at[gi, "precursor_mz"]),
                                    "ce_ev": float(unlab.at[gi, "ce_ev"]),
                                    "anchor_entropy": float(row.entropy),
                                    "mz": unlab.at[gi, "mz"],
                                    "inten": unlab.at[gi, "inten"],
                                })
                # +7.03 Da Decoy null control
                d_mz = t_mz + DECOY_SHIFT_DA
                dmz_d = d_mz * prop_ppm * 1e-6
                m_dec = np.flatnonzero((np.abs(win_pmz - d_mz) <= dmz_d) & (win_gidx != row.unlab_idx))
                if m_dec.size > 0:
                    decoy_hits_by_add[add] += int(m_dec.size)
            if got_partner:
                anchor_paired_specs.add(int(row.unlab_idx))

        tot_r = int(sum(real_hits_by_add.values()))
        tot_d = int(sum(decoy_hits_by_add.values()))
        fdr = float(tot_d / tot_r) if tot_r > 0 else 0.0
        stats = {
            "min_entropy": min_ent,
            "rt_tol_s": rt_tol_s,
            "prop_ppm": prop_ppm,
            "locked_spectra_raw": int(len(sub)),
            "locked_peaks_dedup": int(len(dedup)),
            "locked_unique_ik14": int(dedup["inchikey14"].nunique()),
            "locked_cho_unique_ik14": int(dedup[dedup["is_cho"]]["inchikey14"].nunique()),
            "locked_coconut_unique_ik14": int(dedup[dedup["in_coconut"]]["inchikey14"].nunique()),
            "locked_cho_or_np_unique_ik14": int(dedup[dedup["is_cho_or_np"]]["inchikey14"].nunique()),
            "locked_by_polarity": {str(k): int(v) for k, v in dedup["polarity"].value_counts().items()},
            "locked_by_source_top10": {str(k): int(v) for k, v in dedup["dataset_src"].value_counts().head(10).items()},
            "real_prop_hits": tot_r,
            "decoy_prop_hits": tot_d,
            "fdr_overall": round(fdr, 4),
            "fdr_le_2pct": fdr <= 0.02,
            "unique_propagated_spectra": len(prop_unique_specs),
            "unique_multi_adduct_spectra_incl_paired_anchors": len(prop_unique_specs | anchor_paired_specs),
            "unique_ik14_with_propagated_adduct": len(prop_keys),
            "unique_cho_np_ik14_with_propagated_adduct": len(prop_cho_np_keys),
            "prop_by_adduct": {a: {"real": int(real_hits_by_add[a]), "decoy": int(decoy_hits_by_add[a])} for a in POS_ADDUCTS + NEG_ADDUCTS if real_hits_by_add[a] or decoy_hits_by_add[a]},
        }
        return stats, pack_rows

    # Evaluate default 1.5s / 5ppm across 0.85, 0.80, 0.75 AND tight FBMN windows (0.5s / 3ppm, 0.5s / 5ppm)
    res_85, _ = evaluate_threshold(0.85, rt_tol_s=1.5, prop_ppm=5.0, collect_pack=False)
    res_80, _ = evaluate_threshold(0.80, rt_tol_s=1.5, prop_ppm=5.0, collect_pack=False)
    res_75, _ = evaluate_threshold(0.75, rt_tol_s=1.5, prop_ppm=5.0, collect_pack=False)

    tight_grid: dict[str, dict[str, Any]] = {}
    best_cand: tuple[int, float, str, dict[str, Any], list[dict[str, Any]]] | None = None
    for min_e in (0.75, 0.80, 0.85):
        for rt_t, ppm_t in ((0.5, 3.0), (0.5, 5.0), (0.75, 3.0)):
            label = f"ent_{min_e:.2f}_rt{rt_t}s_{ppm_t:g}ppm"
            st, pr = evaluate_threshold(min_e, rt_tol_s=rt_t, prop_ppm=ppm_t, collect_pack=True)
            tight_grid[label] = {
                "min_entropy": min_e,
                "rt_tol_s": rt_t,
                "prop_ppm": ppm_t,
                "locked_unique_ik14": st["locked_unique_ik14"],
                "locked_cho_or_np_unique_ik14": st["locked_cho_or_np_unique_ik14"],
                "real_prop_hits": st.get("real_prop_hits", 0),
                "decoy_prop_hits": st.get("decoy_prop_hits", 0),
                "fdr_overall": st.get("fdr_overall", 0.0),
                "fdr_le_2pct": st.get("fdr_le_2pct", False),
                "unique_propagated_spectra": st.get("unique_propagated_spectra", 0),
                "pack_rows": len(pr),
            }
            if st.get("fdr_le_2pct", False):
                score = (st["locked_cho_or_np_unique_ik14"], st.get("unique_propagated_spectra", 0))
                if best_cand is None or score > (best_cand[0], best_cand[1]):
                    best_cand = (score[0], score[1], label, st, pr)

    if best_cand is not None:
        _, _, sel_label, sel_res, sel_pack_rows = best_cand
        sel_thr = sel_res["min_entropy"]
    else:
        sel_label = "ent_0.85_rt0.5s_3ppm"
        sel_res, sel_pack_rows = evaluate_threshold(0.85, rt_tol_s=0.5, prop_ppm=3.0, collect_pack=True)
        sel_thr = 0.85

    # W9-G MetaSci gold Bruker timsTOF Pro 2 summary & union with selected IIMN pack
    ms = pd.read_parquet(METASCI_PQ)
    ms_nb = ms[~ms["molecule_key"].isin(banned) & ~ms["inchikey14"].isin(banned)].copy()
    ms_nb["is_cho"] = ms_nb["molecular_formula"].map(is_cho_formula).astype(bool)
    ms_coconut = load_coconut_ik14s(set(ms_nb["inchikey14"].tolist()))
    ms_nb["in_coconut"] = ms_nb["inchikey14"].isin(ms_coconut)
    ms_nb["is_cho_or_np"] = ms_nb["is_cho"] | ms_nb["in_coconut"]

    # Save clean leak-free propagated pack
    pack_df = pd.DataFrame(sel_pack_rows)
    if len(pack_df):
        assert not pack_df["inchikey14"].isin(banned).any(), "LEAKAGE DETECTED in iimn_propagated_pack!"
    OUT_PACK.parent.mkdir(parents=True, exist_ok=True)
    pack_df.to_parquet(OUT_PACK, index=False, compression="zstd")
    pack_sha = sha256_file(OUT_PACK)
    pack_bytes = OUT_PACK.stat().st_size

    # Pack breakdown (polarity, adduct, CE, anchor vs propagated, timsbench vs piper)
    pack_breakdown: dict[str, Any] = {}
    if len(pack_df):
        ce_valid = pack_df["ce_ev"].dropna()
        pack_breakdown = {
            "selected_threshold": sel_thr,
            "n_anchor_rows": int((~pack_df["is_propagated"]).sum()),
            "n_propagated_rows": int(pack_df["is_propagated"].sum()),
            "n_timsbench_rows": int(pack_df["source"].str.contains("timsbench_").sum()),
            "n_piper_rows": int(pack_df["source"].str.contains("piper_").sum()),
            "by_polarity": {str(k): int(v) for k, v in pack_df["polarity"].value_counts().items()},
            "by_adduct": {str(k): int(v) for k, v in pack_df["adduct"].value_counts().items()},
            "n_with_ce": int(len(ce_valid)),
            "ce_ev_top10": {str(round(float(k), 1)): int(v) for k, v in ce_valid.round(1).value_counts().head(10).items()},
        }

    # Union unique CHO/NP IK14s across TIMS-Bench + Piper (at selected threshold) + W9-G MetaSci
    iimn_cho_np_iks = set(pack_df[pack_df["is_cho"] | pack_df["in_coconut"]]["inchikey14"].tolist()) if len(pack_df) else set()
    ms_cho_np_iks = set(ms_nb[ms_nb["is_cho_or_np"]]["inchikey14"].tolist())
    union_cho_np_iks = iimn_cho_np_iks | ms_cho_np_iks
    union_all_iks = (set(pack_df["inchikey14"].tolist()) if len(pack_df) else set()) | set(ms_nb["inchikey14"].tolist())

    gate_400_pass = (len(union_cho_np_iks) >= 400) and bool(sel_res.get("fdr_le_2pct", False))

    audit = {
        "schema": "w12_timsbench_iimn_audit/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 2),
        "leakage_guard": {
            **ban_stats,
            "timsbench_overlap_excluded_10ppm_cos085": n_ov_tb,
            "piper_overlap_excluded_10ppm_cos085": n_ov_pi,
        },
        "unlabelled_corpus": {
            "timsbench_clean_rows": int(len(tb_df) - n_ov_tb),
            "piper_clean_rows": int(len(pi_df) - n_ov_pi),
            "total_clean_rows": int(len(unlab)),
            "timsbench_parquet_sha256": sha256_file(TIMSBENCH_PQ),
        },
        "thresholds": {
            "ent_0.85": res_85,
            "ent_0.80": res_80,
            "ent_0.75": res_75,
        },
        "tight_window_fdr_sweep": tight_grid,
        "w9g_metasci_timstof": {
            "non_banned_spectra": int(len(ms_nb)),
            "non_banned_unique_ik14": int(ms_nb["inchikey14"].nunique()),
            "non_banned_cho_unique_ik14": int(ms_nb[ms_nb["is_cho"]]["inchikey14"].nunique()),
            "non_banned_cho_or_np_unique_ik14": len(ms_cho_np_iks),
        },
        "combined_real_timstof_yield_selected_plus_metasci": {
            "selected_operating_point": sel_label,
            "selected_threshold": sel_thr,
            "selected_fdr": sel_res.get("fdr_overall", 0.0),
            "iimn_propagated_pack_rows": int(len(pack_df)),
            "iimn_propagated_pack_bytes": pack_bytes,
            "iimn_propagated_pack_sha256": pack_sha,
            "pack_breakdown": pack_breakdown,
            "union_unique_ik14": len(union_all_iks),
            "union_unique_cho_np_ik14": len(union_cho_np_iks),
            "clears_400_cho_np_gate": gate_400_pass,
        },
    }
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"[iimn] DONE in {audit['elapsed_s']}s -> {OUT_AUDIT}")
    print("Thresholds summary:")
    for k, v in audit["thresholds"].items():
        print(f"  {k}: locked_ik14={v['locked_unique_ik14']}, cho_np={v['locked_cho_or_np_unique_ik14']}, "
              f"prop_specs={v.get('unique_propagated_spectra', 0)}, fdr={v.get('fdr_overall', 0.0)}")
    print("Combined yield:", json.dumps(audit["combined_real_timstof_yield_selected_plus_metasci"], indent=2))


if __name__ == "__main__":
    main()
