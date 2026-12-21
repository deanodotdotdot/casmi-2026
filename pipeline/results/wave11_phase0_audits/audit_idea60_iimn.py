"""Phase-0 Kill-Test for Idea #60: LC-RT + IIMN/khipu Multi-Adduct Pseudo-Labelling
on Real Bruker timsTOF Extracts (Piper 228k + TIMS-Bench metadata + W9-G MetaSci).

Zero GPU, zero CASMI reads, strictly leak-free (excludes collect_banned_keys() |
final_slice_t1.txt, plus any Piper spectrum within 10 ppm & cos >= 0.85 of dev04 or
data/competition/test.parquet).

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/wave11_phase0_audits/audit_idea60_iimn.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import struct
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MAIN_ROOT = Path("/home/dean/mass-spec")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(threads=1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import cosine as COS

OUT_JSON = ROOT / "pipeline/results/wave11_phase0_audits/audit_idea60_iimn.json"

# Exact monoisotopic adduct mass offsets (m/z = M + offset for z=1)
ADDUCT_OFFSETS: dict[str, float] = {
    "[M+H]+": 1.007276466812,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M-H]-": -1.007276466812,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}

TARGET_POS_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
)
TARGET_NEG_ADDUCTS: tuple[str, ...] = (
    "[M+CH2O2-H]-",
    "[M+Cl]-",
)
DECOY_SHIFT_DA = 7.03
RT_TOL_S = 1.5
ANCHOR_PPM = 5.0
ANCHOR_ENTROPY_MIN = 0.88
ANCHOR_MATCHED_PEAKS_MIN = 6
OVERLAP_PPM = 10.0
OVERLAP_COS_MIN = 0.85

_CHO_RE = re.compile(r"^(?:C\d*)?(?:H\d*)?(?:O\d*)?$")
_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def is_cho_formula(formula: str | None) -> bool:
    if not formula or not isinstance(formula, str):
        return False
    elems = {m.group(1) for m in _ELEM_RE.finditer(formula)}
    return bool(elems) and elems.issubset({"C", "H", "O"}) and "C" in elems


def flatten_spectra(
    mzs_col: Any, ints_col: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack ragged list-of-float columns into flat sorted float64 CSR arrays."""
    n = len(mzs_col)
    offsets = np.zeros(n + 1, dtype=np.int64)
    lens = [len(x) if x is not None else 0 for x in mzs_col]
    np.cumsum(lens, out=offsets[1:])
    total = int(offsets[-1])
    flat_mz = np.empty(total, dtype=np.float64)
    flat_it = np.empty(total, dtype=np.float64)
    for i, (m, it) in enumerate(zip(mzs_col, ints_col)):
        a = int(offsets[i])
        b = int(offsets[i + 1])
        if b == a:
            continue
        ma = np.asarray(m, dtype=np.float64)
        ia = np.asarray(it, dtype=np.float64)
        if ma.size > 1 and np.any(ma[1:] < ma[:-1]):
            ord_idx = np.argsort(ma, kind="mergesort")
            ma = ma[ord_idx]
            ia = ia[ord_idx]
        flat_mz[a:b] = ma
        flat_it[a:b] = ia
    return offsets, flat_mz, flat_it


@njit(cache=False)
def _entropy_and_matches(
    am: np.ndarray,
    ai: np.ndarray,
    ap: float,
    bm: np.ndarray,
    bi: np.ndarray,
    bp: float,
    tol: float,
    below_precursor: float,
) -> tuple[float, int]:
    """Exact Li et al. weighted entropy similarity + 1-to-1 matched peak count."""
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
                av = pa[i]
                bv = pb[j]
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
    p_pmz: np.ndarray,
    p_off: np.ndarray,
    p_mz: np.ndarray,
    p_it: np.ndarray,
    e_pmz: np.ndarray,
    e_off: np.ndarray,
    e_mz: np.ndarray,
    e_it: np.ndarray,
    ppm_tol: float,
    cos_min: float,
    peak_tol: float,
    below_precursor: float,
) -> np.ndarray:
    """Return bool mask of Piper spectra overlapping any eval spectrum (<= ppm_tol & cos >= cos_min)."""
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
            c = COS._fragment_cosine(
                am, ai, pmz, bm, bi, e_pmz[j], peak_tol, below_precursor
            )
            if c >= cos_min:
                out[i] = True
                break
    return out


@njit(cache=False)
def _anchor_lock_batch(
    p_pmz: np.ndarray,
    p_off: np.ndarray,
    p_mz: np.ndarray,
    p_it: np.ndarray,
    r_pmz: np.ndarray,
    r_off: np.ndarray,
    r_mz: np.ndarray,
    r_it: np.ndarray,
    r_key_id: np.ndarray,
    ppm_tol: float,
    ent_min: float,
    min_peaks: int,
    peak_tol: float,
    below_precursor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each Piper spectrum, find best matching reference spectrum >= ent_min & >= min_peaks.

    Returns:
      best_ref_idx: int64[n_p] (-1 if no match)
      best_ent: float64[n_p]
      best_nmatch: int32[n_p]
      n_distinct_keys_passing: int32[n_p] (to detect isomer ambiguity)
    """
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
        b_idx = -1
        b_e = -1.0
        b_m = 0
        first_key = -1
        multi_key = False
        for j in range(lo, hi):
            bm = r_mz[r_off[j] : r_off[j + 1]]
            if bm.shape[0] < min_peaks:
                continue
            bi = r_it[r_off[j] : r_off[j + 1]]
            ent, nm = _entropy_and_matches(
                am, ai, pmz, bm, bi, r_pmz[j], peak_tol, below_precursor
            )
            if ent >= ent_min and nm >= min_peaks:
                k_id = r_key_id[j]
                if first_key == -1:
                    first_key = k_id
                elif k_id != first_key:
                    multi_key = True
                if ent > b_e:
                    b_e = ent
                    b_idx = j
                    b_m = nm
        if b_idx != -1:
            best_ref[i] = b_idx
            best_ent[i] = b_e
            best_nm[i] = b_m
            n_keys[i] = 2 if multi_key else 1
    return best_ref, best_ent, best_nm, n_keys


def load_eval_overlap_spectra() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Load dev04 (4 datasets) + data/competition/test.parquet spectra for 10 ppm & cos>=0.85 overlap exclusion."""
    all_pmz: list[float] = []
    all_mz: list[Any] = []
    all_it: list[Any] = []
    counts: dict[str, int] = {}

    eval_root = MAIN_ROOT / "build/evaluation"
    for ds in (
        "enveda_natural_products",
        "timsbench_plant_standards",
        "public_natural_products",
        "gnps_timstof_stress",
    ):
        ds_dir = eval_root / ds
        acq_files = list(ds_dir.rglob("acquisitions.parquet"))
        pk_files = list(ds_dir.rglob("acquisition_peaks.parquet"))
        if not acq_files or not pk_files:
            continue
        acq = pd.read_parquet(acq_files[0], columns=["acquisition_id", "precursor_mz", "polarity"])
        pk = pd.read_parquet(pk_files[0], columns=["acquisition_id", "mz", "intensity"])
        merged = acq.merge(pk, on="acquisition_id", how="inner")
        # Piper is positive mode; keep positive (or unknown) eval spectra
        pos = merged[merged["polarity"].isin(["+", "positive", "pos"]) | merged["polarity"].isna()]
        counts[ds] = int(len(pos))
        all_pmz.extend(pos["precursor_mz"].to_numpy(dtype=np.float64).tolist())
        all_mz.extend(pos["mz"].tolist())
        all_it.extend(pos["intensity"].tolist())

    test_pq = MAIN_ROOT / "data/competition/test.parquet"
    if test_pq.exists():
        tdf = pd.read_parquet(
            test_pq,
            columns=["precursor_mz", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"],
        )
        tpos = tdf[tdf["ionization_mode"].isin(["positive", "+", "pos"])]
        counts["competition_test_parquet_pos"] = int(len(tpos))
        all_pmz.extend(tpos["precursor_mz"].to_numpy(dtype=np.float64).tolist())
        all_mz.extend(tpos["ms2_mzs"].tolist())
        all_it.extend(tpos["ms2_normalized_intensities"].tolist())

    pmz_arr = np.asarray(all_pmz, dtype=np.float64)
    ord_idx = np.argsort(pmz_arr, kind="mergesort")
    pmz_arr = pmz_arr[ord_idx]
    mzs_sorted = [all_mz[i] for i in ord_idx]
    its_sorted = [all_it[i] for i in ord_idx]
    off, fmz, fit = flatten_spectra(mzs_sorted, its_sorted)
    return pmz_arr, off, fmz, fit, counts


def load_coconut_np_lookup(target_ik14s: set[str]) -> dict[str, dict[str, Any]]:
    """Scan local COCONUT 2.0 CSV for LOTUS/COCONUT/organism annotations of locked keys."""
    csv_path = MAIN_ROOT / "data/coconut/coconut_csv-10-2026.csv"
    out: dict[str, dict[str, Any]] = {}
    if not csv_path.exists() or not target_ik14s:
        return out
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ik = row.get("standard_inchi_key") or ""
            ik14 = ik[:14]
            if ik14 in target_ik14s:
                orgs = (row.get("organisms") or "").strip()
                colls = (row.get("collections") or "").strip()
                has_lotus = "lotus" in colls.lower()
                has_piper = "piper" in orgs.lower()
                has_org = bool(orgs)
                prev = out.get(ik14)
                if prev is None:
                    out[ik14] = {
                        "in_coconut": True,
                        "in_lotus": has_lotus,
                        "has_organism": has_org,
                        "has_piper_taxon": has_piper,
                        "np_classifier_pathway": (row.get("np_classifier_pathway") or "").strip(),
                    }
                else:
                    prev["in_lotus"] = prev["in_lotus"] or has_lotus
                    prev["has_organism"] = prev["has_organism"] or has_org
                    prev["has_piper_taxon"] = prev["has_piper_taxon"] or has_piper
    return out


def inspect_zenodo_tims_bench() -> dict[str, Any]:
    """Query Zenodo 20816379 metadata and read ZIP central directory via HTTP Range request (no 9.1 GB download)."""
    info: dict[str, Any] = {"zenodo_record_id": 20816379, "status": "unchecked"}
    try:
        req = urllib.request.Request(
            "https://zenodo.org/api/records/20816379",
            headers={"User-Agent": "mass-spec-wave11-audit/1.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        info["status"] = "ok"
        info["license"] = (meta.get("metadata", {}).get("license") or {}).get("id")
        info["title"] = meta.get("metadata", {}).get("title")
        files = meta.get("files") or []
        info["top_level_files"] = [
            {"key": f.get("key"), "size_bytes": f.get("size"), "checksum": f.get("checksum")}
            for f in files
        ]
        # Range-read ZIP central directory of data_clean_2026-06-23.zip
        zip_entry = next((f for f in files if str(f.get("key", "")).endswith(".zip")), None)
        if zip_entry is not None:
            url = zip_entry["links"]["self"]
            total_size = int(zip_entry["size"])
            tail_len = min(65536, total_size)
            r_tail = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={total_size - tail_len}-{total_size - 1}",
                    "User-Agent": "mass-spec-wave11-audit/1.0",
                },
            )
            with urllib.request.urlopen(r_tail, timeout=25) as r2:
                tail = r2.read()
            # Locate ZIP64 EOCD locator or standard EOCD
            eocd_pos = tail.rfind(b"PK\x05\x06")
            cd_offset = None
            cd_size = None
            if eocd_pos != -1:
                _, _, _, _, cd_size_32, cd_off_32, _ = struct.unpack(
                    "<HHHHIIH", tail[eocd_pos + 4 : eocd_pos + 22]
                )
                if cd_off_32 == 0xFFFFFFFF or cd_size_32 == 0xFFFFFFFF:
                    loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
                    if loc_pos != -1:
                        _, z64_off, _ = struct.unpack("<IQI", tail[loc_pos + 4 : loc_pos + 20])
                        r_z64 = urllib.request.Request(
                            url,
                            headers={
                                "Range": f"bytes={z64_off}-{z64_off + 64}",
                                "User-Agent": "mass-spec-wave11-audit/1.0",
                            },
                        )
                        with urllib.request.urlopen(r_z64, timeout=25) as r3:
                            z64 = r3.read()
                        if z64[:4] == b"PK\x06\x06":
                            cd_size, cd_offset = struct.unpack("<QQ", z64[40:56])
                else:
                    cd_size = cd_size_32
                    cd_offset = cd_off_32
            if cd_offset is not None and cd_size is not None and cd_size < 10_000_000:
                r_cd = urllib.request.Request(
                    url,
                    headers={
                        "Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}",
                        "User-Agent": "mass-spec-wave11-audit/1.0",
                    },
                )
                with urllib.request.urlopen(r_cd, timeout=30) as r4:
                    cd_buf = r4.read()
                members: list[dict[str, Any]] = []
                pos = 0
                while pos + 46 <= len(cd_buf):
                    if cd_buf[pos : pos + 4] != b"PK\x01\x02":
                        break
                    comp_sz, uncomp_sz, fname_len, extra_len, cmt_len = struct.unpack(
                        "<IIHHH", cd_buf[pos + 20 : pos + 34]
                    )
                    fname = cd_buf[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="replace")
                    extra = cd_buf[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]
                    if uncomp_sz == 0xFFFFFFFF or comp_sz == 0xFFFFFFFF:
                        # Parse ZIP64 extra field (header id 0x0001)
                        ep = 0
                        while ep + 4 <= len(extra):
                            hid, hsz = struct.unpack("<HH", extra[ep : ep + 4])
                            if hid == 0x0001:
                                vals = []
                                vp = ep + 4
                                if uncomp_sz == 0xFFFFFFFF and vp + 8 <= ep + 4 + hsz:
                                    uncomp_sz = struct.unpack("<Q", extra[vp : vp + 8])[0]
                                    vp += 8
                                if comp_sz == 0xFFFFFFFF and vp + 8 <= ep + 4 + hsz:
                                    comp_sz = struct.unpack("<Q", extra[vp : vp + 8])[0]
                                break
                            ep += 4 + hsz
                    members.append(
                        {
                            "name": fname,
                            "uncompressed_bytes": int(uncomp_sz),
                            "compressed_bytes": int(comp_sz),
                            "excluded_nist": "all_sorted_library_spectra" in fname,
                        }
                    )
                    pos += 46 + fname_len + extra_len + cmt_len
                study_mgfs = [
                    m for m in members if m["name"].lower().endswith(".mgf") and not m["excluded_nist"]
                ]
                study_tables = [
                    m
                    for m in members
                    if (m["name"].lower().endswith(".csv") or m["name"].lower().endswith(".parquet") or m["name"].lower().endswith(".pq"))
                    and not m["excluded_nist"]
                ]
                info["zip_member_count"] = len(members)
                info["study_mgf_count"] = len(study_mgfs)
                info["study_mgf_total_mb"] = round(sum(m["uncompressed_bytes"] for m in study_mgfs) / 1e6, 2)
                info["study_mgfs"] = study_mgfs[:30]
                info["non_nist_tables"] = study_tables[:30]
                info["excluded_nist_members"] = [m for m in members if m["excluded_nist"]]
    except Exception as exc:
        info["status"] = f"error: {exc!r}"
    return info


def main() -> None:
    t0 = time.time()
    print("[#60] Collecting banned keys (zero CASMI reads)...")
    banned, ban_stats = collect_banned_keys(MAIN_ROOT)

    # 1. Inspect Piper parquet
    piper_path = MAIN_ROOT / "build/track3_timstof_ssl_piper/spectra.parquet"
    pf = pq.ParquetFile(piper_path)
    piper_cols = [f.name for f in pf.schema_arrow]
    print(f"[#60] Loading Piper parquet: {piper_path} ({pf.metadata.num_rows} rows)...")
    piper = pd.read_parquet(
        piper_path,
        columns=[
            "run",
            "precursor_id",
            "rt_s",
            "im",
            "precursor_mz",
            "polarity",
            "collision_energy_ev",
            "mz",
            "intensity",
            "kept",
            "excluded_overlap",
        ],
    )
    piper_total = int(len(piper))
    piper_kept = piper[piper["kept"] & (~piper["excluded_overlap"])].reset_index(drop=True)
    print(f"[#60] Piper kept & non-overlap: {len(piper_kept)} rows across {piper_kept['run'].nunique()} runs")

    # 2. Explicit 10 ppm & cos >= 0.85 overlap exclusion against dev04 + test.parquet
    print("[#60] Checking 10 ppm & cos >= 0.85 overlap against dev04 + test.parquet...")
    e_pmz, e_off, e_mz, e_it, eval_counts = load_eval_overlap_spectra()
    p_pmz_all = piper_kept["precursor_mz"].to_numpy(dtype=np.float64)
    p_off_all, p_mz_all, p_it_all = flatten_spectra(piper_kept["mz"], piper_kept["intensity"])
    ov_mask = _check_overlap_mask(
        p_pmz_all,
        p_off_all,
        p_mz_all,
        p_it_all,
        e_pmz,
        e_off,
        e_mz,
        e_it,
        OVERLAP_PPM,
        OVERLAP_COS_MIN,
        COS.TOL_DA,
        COS.BELOW_PRECURSOR,
    )
    n_extra_overlap = int(ov_mask.sum())
    print(f"[#60] Extra overlap excluded (10 ppm & cos >= 0.85): {n_extra_overlap}")
    piper_clean = piper_kept[~ov_mask].reset_index(drop=True)

    # 3. Load non-e180, non-banned positive-mode reference spectra from combined.parquet
    print("[#60] Loading non-e180 non-banned reference library from combined.parquet...")
    ref_df = pd.read_parquet(
        MAIN_ROOT / "build/clean/combined.parquet",
        columns=[
            "ingest_lib",
            "molecule_key",
            "inchikey14",
            "molecular_formula",
            "ionization_mode",
            "adduct",
            "precursor_mz",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    ref_non_e180_all = ref_df[ref_df["ingest_lib"] != "enveda-180"]
    n_ref_non_e180_keys_before_ban = int(ref_non_e180_all["molecule_key"].nunique())
    ref_non_e180_nb = ref_non_e180_all[~ref_non_e180_all["molecule_key"].isin(banned)]
    n_ref_non_e180_keys_after_ban = int(ref_non_e180_nb["molecule_key"].nunique())

    ref_pos = ref_non_e180_nb[
        (ref_non_e180_nb["ionization_mode"] == "positive")
        & ref_non_e180_nb["adduct"].isin(list(ADDUCT_OFFSETS.keys()))
        & ref_non_e180_nb["precursor_mz"].notna()
    ].copy()
    ref_pos.sort_values("precursor_mz", inplace=True, kind="mergesort")
    ref_pos.reset_index(drop=True, inplace=True)
    print(
        f"[#60] Reference non-e180 keys: {n_ref_non_e180_keys_before_ban} total -> "
        f"{n_ref_non_e180_keys_after_ban} non-banned; pos known-adduct spectra: {len(ref_pos)}"
    )

    # Encode molecule_key -> int64 id
    key_codes, key_uniques = pd.factorize(ref_pos["molecule_key"], sort=False)
    r_pmz = ref_pos["precursor_mz"].to_numpy(dtype=np.float64)
    r_key_id = key_codes.astype(np.int64)
    r_off, r_mz, r_it = flatten_spectra(ref_pos["ms2_mzs"], ref_pos["ms2_normalized_intensities"])

    # Rebuild flat arrays for piper_clean
    p_pmz = piper_clean["precursor_mz"].to_numpy(dtype=np.float64)
    p_off, p_mz, p_it = flatten_spectra(piper_clean["mz"], piper_clean["intensity"])

    # 4. Run Anchor Lock at strict gate (entropy >= 0.88) AND sensitivity thresholds (0.80, 0.75)
    t_lock = time.time()
    print("[#60] Running anchor lock (sensitivity >= 0.75, strict >= 0.88, >= 6 matched peaks, <= 5 ppm)...")
    best_ref_75, best_ent_75, best_nm_75, n_keys_75 = _anchor_lock_batch(
        p_pmz,
        p_off,
        p_mz,
        p_it,
        r_pmz,
        r_off,
        r_mz,
        r_it,
        r_key_id,
        ANCHOR_PPM,
        0.75,
        ANCHOR_MATCHED_PEAKS_MIN,
        COS.TOL_DA,
        COS.BELOW_PRECURSOR,
    )
    print(
        f"[#60] Anchor lock done in {time.time() - t_lock:.1f}s: "
        f"ent>=0.75: {int((best_ref_75 >= 0).sum())}, "
        f"ent>=0.80: {int((best_ent_75 >= 0.80).sum())}, "
        f"ent>=0.85: {int((best_ent_75 >= 0.85).sum())}, "
        f"ent>=0.88: {int((best_ent_75 >= 0.88).sum())}"
    )

    def build_anchors_df(min_ent: float) -> pd.DataFrame:
        idx = np.flatnonzero((best_ref_75 >= 0) & (best_ent_75 >= min_ent))
        rows: list[dict[str, Any]] = []
        for pi in idx:
            ri = int(best_ref_75[pi])
            mkey = str(ref_pos.at[ri, "molecule_key"])
            ik14 = str(ref_pos.at[ri, "inchikey14"] or mkey[:14])
            adduct = str(ref_pos.at[ri, "adduct"])
            formula = str(ref_pos.at[ri, "molecular_formula"] or "")
            pmz_val = float(p_pmz[pi])
            neutral_mass = pmz_val - ADDUCT_OFFSETS[adduct]
            rows.append(
                {
                    "piper_idx": int(pi),
                    "run": str(piper_clean.at[pi, "run"]),
                    "precursor_id": int(piper_clean.at[pi, "precursor_id"]),
                    "rt_s": float(piper_clean.at[pi, "rt_s"]),
                    "im": float(piper_clean.at[pi, "im"]),
                    "precursor_mz": pmz_val,
                    "molecule_key": mkey,
                    "inchikey14": ik14,
                    "formula": formula,
                    "is_cho": is_cho_formula(formula),
                    "anchor_adduct": adduct,
                    "neutral_mass": neutral_mass,
                    "entropy": float(best_ent_75[pi]),
                    "matched_peaks": int(best_nm_75[pi]),
                    "unambiguous_key": int(n_keys_75[pi]) == 1,
                }
            )
        return pd.DataFrame(rows)

    anchors_df_75 = build_anchors_df(0.75)
    locked_ik14s_75 = set(anchors_df_75["inchikey14"].tolist()) if len(anchors_df_75) else set()
    print(f"[#60] Checking COCONUT/LOTUS plant-taxon annotations for {len(locked_ik14s_75)} locked IK14s (ent>=0.75)...")
    coconut_map = load_coconut_np_lookup(locked_ik14s_75)

    def annotate_np(df_a: pd.DataFrame) -> pd.DataFrame:
        if len(df_a):
            df_a["in_coconut"] = df_a["inchikey14"].map(lambda k: k in coconut_map)
            df_a["in_lotus"] = df_a["inchikey14"].map(
                lambda k: bool(coconut_map.get(k, {}).get("in_lotus", False))
            )
            df_a["has_organism"] = df_a["inchikey14"].map(
                lambda k: bool(coconut_map.get(k, {}).get("has_organism", False))
            )
            df_a["has_piper_taxon"] = df_a["inchikey14"].map(
                lambda k: bool(coconut_map.get(k, {}).get("has_piper_taxon", False))
            )
            df_a["is_cho_or_np"] = df_a["is_cho"] | df_a["in_coconut"]
        return df_a

    anchors_df_75 = annotate_np(anchors_df_75)
    anchors_df_80 = anchors_df_75[anchors_df_75["entropy"] >= 0.80].copy() if len(anchors_df_75) else anchors_df_75.copy()
    anchors_df = anchors_df_75[anchors_df_75["entropy"] >= ANCHOR_ENTROPY_MIN].copy() if len(anchors_df_75) else anchors_df_75.copy()

    # 5. Co-eluting LC-RT + IIMN Multi-Adduct Propagation + +7.03 Da Decoy Null Control
    print("[#60] Running LC-RT (|ΔRT| <= 1.5 s) multi-adduct propagation & +7.03 Da decoy null control...")
    # Index piper_clean by run, sorted by rt_s for fast range queries
    run_index: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for run_name, grp in piper_clean.groupby("run", sort=False):
        ord_rt = np.argsort(grp["rt_s"].to_numpy(dtype=np.float64), kind="mergesort")
        run_index[str(run_name)] = (
            grp["rt_s"].to_numpy(dtype=np.float64)[ord_rt],
            grp["precursor_mz"].to_numpy(dtype=np.float64)[ord_rt],
            grp["precursor_id"].to_numpy(dtype=np.int64)[ord_rt],
            grp.index.to_numpy(dtype=np.int64)[ord_rt],
        )

    def run_propagation(ppm_tol: float, subset_df: pd.DataFrame) -> dict[str, Any]:
        real_hits_by_adduct: Counter[str] = Counter()
        decoy_hits_by_adduct: Counter[str] = Counter()
        real_unique_spectra: set[int] = set()
        decoy_unique_spectra: set[int] = set()
        real_unique_spectra_by_adduct: dict[str, set[int]] = defaultdict(set)
        keys_with_propagated_adduct: set[str] = set()
        cho_np_keys_with_propagated: set[str] = set()
        # Deduplicate anchors per (run, molecule_key, rt_bin_1s) to avoid double-counting duplicate scans of the same elution peak
        if len(subset_df) == 0:
            return {
                "ppm_tol": ppm_tol,
                "n_anchor_spectra": 0,
                "n_anchor_peaks_dedup": 0,
                "real_hits_total": 0,
                "decoy_hits_total": 0,
                "fdr_overall": 0.0,
                "unique_propagated_spectra": 0,
                "unique_total_multi_adduct_spectra_incl_paired_anchors": 0,
                "unique_keys_with_propagated_adduct": 0,
                "unique_cho_np_keys_with_propagated_adduct": 0,
                "per_adduct": {},
            }

        # Keep best-entropy anchor per (run, molecule_key, anchor_adduct, round(rt_s / 3.0))
        dedup = subset_df.copy()
        dedup["rt_cluster"] = np.round(dedup["rt_s"] / 3.0).astype(int)
        dedup.sort_values("entropy", ascending=False, inplace=True)
        dedup = dedup.drop_duplicates(subset=["run", "molecule_key", "anchor_adduct", "rt_cluster"])

        anchor_spectra_with_partner: set[int] = set()
        for row in dedup.itertuples(index=False):
            rts, pmzs, pids, gidxs = run_index[row.run]
            lo = int(np.searchsorted(rts, row.rt_s - RT_TOL_S, side="left"))
            hi = int(np.searchsorted(rts, row.rt_s + RT_TOL_S, side="right"))
            if lo >= hi:
                continue
            win_pmz = pmzs[lo:hi]
            win_gidx = gidxs[lo:hi]
            got_any_partner = False
            for add in TARGET_POS_ADDUCTS:
                if add == row.anchor_adduct:
                    continue
                target_mz = row.neutral_mass + ADDUCT_OFFSETS[add]
                if target_mz < 50.0 or target_mz > 1000.0:
                    continue
                dmz = target_mz * ppm_tol * 1e-6
                # Real matches (excluding self)
                m_real = np.flatnonzero(
                    (np.abs(win_pmz - target_mz) <= dmz) & (win_gidx != row.piper_idx)
                )
                if m_real.size > 0:
                    real_hits_by_adduct[add] += int(m_real.size)
                    got_any_partner = True
                    for idx_local in m_real:
                        gi = int(win_gidx[idx_local])
                        real_unique_spectra.add(gi)
                        real_unique_spectra_by_adduct[add].add(gi)
                    keys_with_propagated_adduct.add(row.molecule_key)
                    if row.is_cho_or_np:
                        cho_np_keys_with_propagated.add(row.molecule_key)

                # +7.03 Da Decoy null control
                decoy_mz = target_mz + DECOY_SHIFT_DA
                dmz_d = decoy_mz * ppm_tol * 1e-6
                m_dec = np.flatnonzero(
                    (np.abs(win_pmz - decoy_mz) <= dmz_d) & (win_gidx != row.piper_idx)
                )
                if m_dec.size > 0:
                    decoy_hits_by_adduct[add] += int(m_dec.size)
                    for idx_local in m_dec:
                        decoy_unique_spectra.add(int(win_gidx[idx_local]))
            if got_any_partner:
                anchor_spectra_with_partner.add(int(row.piper_idx))

        total_real = int(sum(real_hits_by_adduct.values()))
        total_decoy = int(sum(decoy_hits_by_adduct.values()))
        fdr_all = float(total_decoy / total_real) if total_real > 0 else 1.0
        per_adduct = {}
        for add in TARGET_POS_ADDUCTS + TARGET_NEG_ADDUCTS:
            rh = int(real_hits_by_adduct.get(add, 0))
            dh = int(decoy_hits_by_adduct.get(add, 0))
            per_adduct[add] = {
                "real_hits": rh,
                "decoy_hits": dh,
                "fdr": round(dh / rh, 4) if rh > 0 else None,
                "unique_propagated_spectra": len(real_unique_spectra_by_adduct.get(add, set())),
            }
        # Total multi-adduct spectra = unique propagated spectra + anchor spectra that have >=1 partner (or all locked anchor spectra)
        union_multi = real_unique_spectra | anchor_spectra_with_partner
        return {
            "ppm_tol": ppm_tol,
            "n_anchor_spectra": int(len(subset_df)),
            "n_anchor_peaks_dedup": int(len(dedup)),
            "real_hits_total": total_real,
            "decoy_hits_total": total_decoy,
            "fdr_overall": round(fdr_all, 4),
            "unique_propagated_spectra": len(real_unique_spectra),
            "unique_decoy_spectra": len(decoy_unique_spectra),
            "unique_anchor_spectra_with_partner": len(anchor_spectra_with_partner),
            "unique_total_multi_adduct_spectra_incl_paired_anchors": len(union_multi),
            "unique_keys_with_propagated_adduct": len(keys_with_propagated_adduct),
            "unique_cho_np_keys_with_propagated_adduct": len(cho_np_keys_with_propagated),
            "per_adduct": per_adduct,
        }

    prop_5ppm_all = run_propagation(5.0, anchors_df)
    prop_10ppm_all = run_propagation(10.0, anchors_df)
    prop_5ppm_np = (
        run_propagation(5.0, anchors_df[anchors_df["is_cho_or_np"]])
        if len(anchors_df)
        else run_propagation(5.0, anchors_df)
    )
    prop_5ppm_unambig = (
        run_propagation(5.0, anchors_df[anchors_df["unambiguous_key"]])
        if len(anchors_df)
        else run_propagation(5.0, anchors_df)
    )
    sensitivity_sweep = {
        "ent_0.80_5ppm": {
            "locked_spectra": int(len(anchors_df_80)),
            "locked_unique_keys": int(anchors_df_80["molecule_key"].nunique()) if len(anchors_df_80) else 0,
            "locked_cho_or_np_unique_keys": int(anchors_df_80[anchors_df_80["is_cho_or_np"]]["molecule_key"].nunique()) if len(anchors_df_80) else 0,
            "propagation": run_propagation(5.0, anchors_df_80),
        },
        "ent_0.75_5ppm": {
            "locked_spectra": int(len(anchors_df_75)),
            "locked_unique_keys": int(anchors_df_75["molecule_key"].nunique()) if len(anchors_df_75) else 0,
            "locked_cho_or_np_unique_keys": int(anchors_df_75[anchors_df_75["is_cho_or_np"]]["molecule_key"].nunique()) if len(anchors_df_75) else 0,
            "propagation": run_propagation(5.0, anchors_df_75),
        },
    }

    # 6. W9-G MetaSci Gold Bruker timsTOF Summary
    ms = pd.read_parquet(MAIN_ROOT / "build/track1_w9g_metasci_timstof/metasci_clean.parquet")
    ms_nb = ms[~ms["molecule_key"].isin(banned)].copy()
    ms_nb["is_cho"] = ms_nb["molecular_formula"].map(is_cho_formula)
    metasci_summary = {
        "total_spectra": int(len(ms)),
        "non_banned_spectra": int(len(ms_nb)),
        "non_banned_unique_keys": int(ms_nb["molecule_key"].nunique()),
        "non_banned_cho_unique_keys": int(ms_nb[ms_nb["is_cho"]]["molecule_key"].nunique()),
        "non_banned_adducts": {str(k): int(v) for k, v in ms_nb["adduct"].value_counts().items()},
        "non_banned_non_mh_adduct_spectra": int((~ms_nb["adduct"].isin(["[M+H]+", "[M-H]-"])).sum()),
    }

    # 7. Zenodo 20816379 TIMS-Bench metadata
    print("[#60] Checking Zenodo 20816379 (TIMS-Bench) metadata & ZIP directory...")
    tims_bench_info = inspect_zenodo_tims_bench()

    # Anchor summary stats
    anchor_summary = {
        "locked_spectra_total": int(len(anchors_df)),
        "locked_unique_keys_total": int(anchors_df["molecule_key"].nunique()) if len(anchors_df) else 0,
        "locked_unambiguous_spectra": int(anchors_df["unambiguous_key"].sum()) if len(anchors_df) else 0,
        "locked_unambiguous_unique_keys": int(
            anchors_df[anchors_df["unambiguous_key"]]["molecule_key"].nunique()
        )
        if len(anchors_df)
        else 0,
        "locked_cho_unique_keys": int(anchors_df[anchors_df["is_cho"]]["molecule_key"].nunique())
        if len(anchors_df)
        else 0,
        "locked_coconut_unique_keys": int(anchors_df[anchors_df["in_coconut"]]["molecule_key"].nunique())
        if len(anchors_df)
        else 0,
        "locked_lotus_unique_keys": int(anchors_df[anchors_df["in_lotus"]]["molecule_key"].nunique())
        if len(anchors_df)
        else 0,
        "locked_organism_annotated_unique_keys": int(
            anchors_df[anchors_df["has_organism"]]["molecule_key"].nunique()
        )
        if len(anchors_df)
        else 0,
        "locked_piper_taxon_unique_keys": int(
            anchors_df[anchors_df["has_piper_taxon"]]["molecule_key"].nunique()
        )
        if len(anchors_df)
        else 0,
        "locked_cho_or_np_unique_keys": int(
            anchors_df[anchors_df["is_cho_or_np"]]["molecule_key"].nunique()
        )
        if len(anchors_df)
        else 0,
        "locked_anchor_adducts": {
            str(k): int(v) for k, v in anchors_df["anchor_adduct"].value_counts().items()
        }
        if len(anchors_df)
        else {},
    }

    # Kill Gate evaluation:
    # KILL before GPU if < 400 leak-free unique CHO/NP structures OR < 1,500 real timsTOF multi-adduct spectra pass +7.03 Da decoy FDR <= 2%.
    fdr_pass = prop_5ppm_all["fdr_overall"] <= 0.02
    n_cho_np_structs = anchor_summary["locked_cho_or_np_unique_keys"]
    n_multi_adduct_spectra = prop_5ppm_all["unique_total_multi_adduct_spectra_incl_paired_anchors"]
    n_propagated_only = prop_5ppm_all["unique_propagated_spectra"]
    gate_pass = (n_cho_np_structs >= 400) and (n_multi_adduct_spectra >= 1500) and fdr_pass
    verdict = "PASS" if gate_pass else "KILL"

    result = {
        "idea": 60,
        "name": "LC-RT + IIMN/khipu Multi-Adduct Pseudo-Labelling on Real Bruker timsTOF Extracts",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": verdict,
        "kill_gate": {
            "min_unique_cho_np_structures": 400,
            "min_real_timstof_multi_adduct_spectra": 1500,
            "max_decoy_fdr": 0.02,
            "observed_unique_cho_np_structures_locked": n_cho_np_structs,
            "observed_unique_cho_np_structures_with_propagated_adduct": prop_5ppm_all[
                "unique_cho_np_keys_with_propagated_adduct"
            ],
            "observed_propagated_spectra_5ppm": n_propagated_only,
            "observed_multi_adduct_spectra_incl_paired_anchors_5ppm": n_multi_adduct_spectra,
            "observed_decoy_fdr_5ppm": prop_5ppm_all["fdr_overall"],
            "passed_structures": n_cho_np_structs >= 400,
            "passed_spectra": n_multi_adduct_spectra >= 1500,
            "passed_fdr": fdr_pass,
        },
        "leakage_guard": {
            "banned_stats": ban_stats,
            "eval_overlap_sources": eval_counts,
            "piper_extra_overlap_excluded_10ppm_cos085": n_extra_overlap,
        },
        "piper_dataset": {
            "path": str(piper_path),
            "columns": piper_cols,
            "has_rt_s": "rt_s" in piper_cols,
            "has_im": "im" in piper_cols,
            "total_rows": piper_total,
            "kept_non_overlap_rows": int(len(piper_kept)),
            "clean_after_dev04_test_overlap_rows": int(len(piper_clean)),
            "n_runs": int(piper_clean["run"].nunique()),
            "polarities": {str(k): int(v) for k, v in piper_clean["polarity"].value_counts().items()},
            "rt_s_min": round(float(piper_clean["rt_s"].min()), 2),
            "rt_s_max": round(float(piper_clean["rt_s"].max()), 2),
        },
        "reference_library": {
            "non_e180_unique_keys_before_ban": n_ref_non_e180_keys_before_ban,
            "non_e180_unique_keys_after_ban": n_ref_non_e180_keys_after_ban,
            "pos_known_adduct_spectra": int(len(ref_pos)),
        },
        "anchor_lock": anchor_summary,
        "propagation_5ppm_all": prop_5ppm_all,
        "propagation_10ppm_all": prop_10ppm_all,
        "propagation_5ppm_cho_np": prop_5ppm_np,
        "propagation_5ppm_unambiguous": prop_5ppm_unambig,
        "sensitivity_sweep": sensitivity_sweep,
        "w9g_metasci_timstof": metasci_summary,
        "tims_bench_zenodo_20816379": tims_bench_info,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[#60] DONE in {result['elapsed_s']}s -> verdict={verdict} | written to {OUT_JSON}")
    print(json.dumps(result["kill_gate"], indent=2))
    print("Anchor lock:", json.dumps(anchor_summary, indent=2))
    print("Propagation 5ppm:", json.dumps(prop_5ppm_all, indent=2))


if __name__ == "__main__":
    main()
