"""Pure-parser cleaner for MetaboScape Schema A/B CSV + MGF exports (MSV000101494 MetaSci Bruker timsTOF Pro 2).

Zero network calls at import or runtime: compound structure resolution is supplied by the caller as a mapping
`f"{name.lower()}||{formula}" -> clean.chem.normalize(...)` dict, and every spectrum is joined strictly to its
paired CSV (Schema B by exact `FEATURE_ID`; Schema A by `|dRT| <= 0.03 min` and `|dm/z| <= 0.005 Da` with
unique-compound enforcement) before cleaning through `clean.adducts` and `clean.peaks`.
"""
from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from clean import adducts as A
from clean import peaks as P

INGEST_LIB = "metasci_msv000101494"
LICENCE = "CC0 1.0"
INSTRUMENT_TYPE = "timsTOF"
INSTRUMENT_CLASS = "Q-TOF"
ACTIVATION = "CID"
SCHEMA_A_RT_TOL_MIN = 0.03
SCHEMA_A_MZ_TOL_DA = 0.005
MAX_PPM_ERROR = 10.0
MIN_PEAKS = 2

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula(formula: str) -> dict[str, int] | None:
    """Parse a chemical formula string into element counts; None if empty or unparseable."""
    if not formula:
        return None
    s = re.sub(r"[0-9]*[+-]+$", "", formula.strip()).strip()
    if not s:
        return None
    counts: dict[str, int] = {}
    pos = 0
    for m in _ELEM_RE.finditer(s):
        if m.start() != pos:
            return None
        el, num = m.group(1), m.group(2)
        counts[el] = counts.get(el, 0) + (int(num) if num else 1)
        pos = m.end()
    if pos != len(s) or not counts:
        return None
    return counts


def formula_matches(csv_formula: str, rdkit_formula: str) -> bool:
    """True when two chemical formula strings parse to identical element counts."""
    c1, c2 = parse_formula(csv_formula), parse_formula(rdkit_formula)
    return bool(c1 is not None and c2 is not None and c1 == c2)


def is_deuterated_formula(formula: str) -> bool:
    """True when a parsed formula contains deuterium (`D`)."""
    c = parse_formula(formula)
    return bool(c and "D" in c)


def normalize_run_key(stem: str) -> str:
    """Normalize a MetaboScape CSV/MGF stem to pair MGFs 1-to-1 with their annotation CSV."""
    s = re.sub(r"\s+", " ", stem.strip())
    m = re.match(r"^([A-Za-z]+\s+\d+(?:\.\d+)?)\s*-\s*.*\b(POS|NEG)\b$", s, re.IGNORECASE)
    if m:
        return f"{m.group(1).upper()}::{m.group(2).upper()}"
    return s.upper()


def make_observation_key(source_id: str, molecule_key: str, adduct: str, peak_fp: str) -> str:
    """Deterministic 20-char observation key disjoint from base combined.parquet keys."""
    h = hashlib.sha1(f"metasci|{source_id}|{molecule_key}|{adduct}|{peak_fp}".encode("utf-8")).hexdigest()[:16]
    return f"ms2m{h}"


def parse_csv(path: Path | str) -> tuple[str, list[dict[str, Any]]]:
    """Parse one MetaboScape annotation CSV (Schema A or B) into `(schema, named_rows)`."""
    p = Path(path)
    with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        if "NAME_METABOSCAPE" in cols:
            schema = "B"
            name_c, form_c, kegg_c, cas_c = "NAME_METABOSCAPE", "MOLECULAR_FORMULA", "KEGG", "CAS"
        elif "Name" in cols and "Formula" in cols:
            schema = "A"
            name_c, form_c, kegg_c, cas_c = "Name", "Formula", "KEGG", "CAS"
        else:
            raise ValueError(f"Unknown MetaboScape CSV schema in {p.name}: {sorted(cols)}")

        named_rows: list[dict[str, Any]] = []
        for row in reader:
            name = (row.get(name_c) or "").strip()
            if not name:
                continue
            form = (row.get(form_c) or "").strip()
            kegg = (row.get(kegg_c) or "").strip()
            cas = (row.get(cas_c) or "").strip()
            ckey = f"{name.lower()}||{form}"
            if schema == "B":
                fid = (row.get("FEATURE_ID") or "").strip()
                adduct_raw = (row.get("ADDUCT") or "").strip()
                if adduct_raw.upper().startswith("ION="):
                    adduct_raw = adduct_raw[4:].strip()
                try:
                    rt_val = float(row.get("RT") or "nan")
                except ValueError:
                    rt_val = float("nan")
                try:
                    mz_val = float(row.get("PEPMASS") or "nan")
                except ValueError:
                    mz_val = float("nan")
                named_rows.append({
                    "ckey": ckey, "name": name, "formula": form, "kegg": kegg, "cas": cas,
                    "feature_id": fid, "rt_sec": rt_val, "mz": mz_val, "adduct_raw": adduct_raw,
                })
            else:
                try:
                    rt_min = float(row.get("RT") or "nan")
                except ValueError:
                    rt_min = float("nan")
                try:
                    mz_val = float(row.get("m/z") or "nan")
                except ValueError:
                    mz_val = float("nan")
                named_rows.append({
                    "ckey": ckey, "name": name, "formula": form, "kegg": kegg, "cas": cas,
                    "feature_id": "", "rt_min": rt_min, "mz": mz_val, "adduct_raw": "",
                })
    return schema, named_rows


def parse_mgf_ms2(path: Path | str) -> list[dict[str, Any]]:
    """Parse MSLEVEL=2 spectra from a MetaboScape MGF file (strict text parsing only)."""
    p = Path(path)
    blocks: list[dict[str, Any]] = []
    in_ions = False
    hdr: dict[str, str] = {}
    mzs: list[float] = []
    its: list[float] = []

    with p.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                in_ions = True
                hdr = {}
                mzs = []
                its = []
            elif line == "END IONS":
                if in_ions and hdr.get("MSLEVEL") == "2":
                    try:
                        pepmass = float(hdr["PEPMASS"].split()[0])
                    except Exception:
                        pepmass = float("nan")
                    try:
                        rt_sec = float(hdr.get("RTINSECONDS", "nan"))
                    except Exception:
                        rt_sec = float("nan")
                    blocks.append({
                        "feature_id": hdr.get("FEATURE_ID", hdr.get("SCANS", "")).strip(),
                        "scans": hdr.get("SCANS", "").strip(),
                        "pepmass": pepmass,
                        "rt_sec": rt_sec,
                        "ion": hdr.get("ION", "").strip(),
                        "polarity": hdr.get("POLARITY", "").strip().upper(),
                        "charge": hdr.get("CHARGE", "").strip(),
                        "mzs": np.asarray(mzs, dtype=np.float64),
                        "its": np.asarray(its, dtype=np.float64),
                    })
                in_ions = False
            elif in_ions:
                if "=" in line:
                    k, v = line.split("=", 1)
                    hdr[k.strip().upper()] = v.strip()
                else:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            mzs.append(float(parts[0]))
                            its.append(float(parts[1]))
                        except ValueError:
                            pass
    return blocks


def match_block(
    blk: dict[str, Any],
    schema: str,
    named_rows: list[dict[str, Any]],
    *,
    by_fid: dict[str, list[dict[str, Any]]] | None = None,
    rt_tol_min: float = SCHEMA_A_RT_TOL_MIN,
    mz_tol_da: float = SCHEMA_A_MZ_TOL_DA,
) -> tuple[dict[str, Any] | None, str]:
    """Match one MS2 MGF block to its unique named CSV row; returns `(row_or_None, status)`."""
    if schema == "B":
        if by_fid is None:
            by_fid = {}
            for r in named_rows:
                if r.get("feature_id"):
                    by_fid.setdefault(r["feature_id"], []).append(r)
        matches = by_fid.get(blk["feature_id"], [])
        if not matches:
            return None, "unmatched_mgf_ms2"
        if len({m["ckey"] for m in matches}) > 1:
            return None, "dropped_ambiguous_multi_match"
        return matches[0], "ok"

    if not (np.isfinite(blk["rt_sec"]) and np.isfinite(blk["pepmass"])):
        return None, "dropped_missing_rt_or_mz"
    rt_min = blk["rt_sec"] / 60.0
    matches = [
        r
        for r in named_rows
        if np.isfinite(r["rt_min"])
        and np.isfinite(r["mz"])
        and abs(rt_min - r["rt_min"]) <= rt_tol_min
        and abs(blk["pepmass"] - r["mz"]) <= mz_tol_da
    ]
    if not matches:
        return None, "unmatched_mgf_ms2"
    if len({r["ckey"] for r in matches}) > 1:
        return None, "dropped_ambiguous_multi_match"
    return matches[0], "ok"


def clean_pair(
    csv_path: Path | str,
    mgf_path: Path | str,
    resolved: dict[str, dict[str, Any]],
    *,
    seen_obs_keys: set[str] | None = None,
    max_ppm: float = MAX_PPM_ERROR,
    min_peaks: int = MIN_PEAKS,
    rt_tol_min: float = SCHEMA_A_RT_TOL_MIN,
    mz_tol_da: float = SCHEMA_A_MZ_TOL_DA,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Clean one paired MetaboScape CSV + MGF into `clean.schema` rows using pre-resolved compound structures."""
    mgf_p = Path(mgf_path)
    schema, named_rows = parse_csv(csv_path)
    ms2_blocks = parse_mgf_ms2(mgf_p)
    stats: Counter[str] = Counter()
    stats["mgf_ms2_total"] += len(ms2_blocks)
    seen = seen_obs_keys if seen_obs_keys is not None else set()

    by_fid: dict[str, list[dict[str, Any]]] | None = None
    if schema == "B":
        by_fid = {}
        for r in named_rows:
            if r["feature_id"]:
                by_fid.setdefault(r["feature_id"], []).append(r)

    rows: list[dict[str, Any]] = []
    for blk in ms2_blocks:
        m, status = match_block(blk, schema, named_rows, by_fid=by_fid, rt_tol_min=rt_tol_min, mz_tol_da=mz_tol_da)
        if m is None:
            stats[status] += 1
            continue
        stats[f"matched_schema_{schema}"] += 1
        ckey = m["ckey"]
        if is_deuterated_formula(m["formula"]):
            stats["dropped_deuterated"] += 1
            continue
        if ckey not in resolved:
            stats["dropped_unresolved_compound"] += 1
            continue
        norm = resolved[ckey]
        if m["formula"] and not formula_matches(m["formula"], norm["molecular_formula"]):
            stats["dropped_formula_mismatch"] += 1
            continue

        adduct_orig = blk["ion"] or m["adduct_raw"]
        adduct = A.norm_adduct(adduct_orig)
        if adduct is None:
            stats["dropped_invalid_adduct"] += 1
            continue

        prec_mz = float(blk["pepmass"])
        if not np.isfinite(prec_mz) or prec_mz <= 0:
            stats["dropped_bad_precursor"] += 1
            continue
        err_ppm = float(A.ppm_error(prec_mz, norm["exact_mass"], adduct))
        if not np.isfinite(err_ppm) or abs(err_ppm) > max_ppm:
            stats["dropped_ppm_gt_10"] += 1
            continue

        cleaned = P.clean_peaks(blk["mzs"], blk["its"], precursor_mz=prec_mz)
        if cleaned is None:
            stats["dropped_empty_peaks"] += 1
            continue
        c_mz, c_it, n_raw, discarded = cleaned
        if len(c_mz) < min_peaks:
            stats["dropped_lt_2_peaks"] += 1
            continue

        ion_mode = A.polarity(adduct)
        if blk["polarity"] in ("POS", "NEG"):
            exp_mode = "positive" if blk["polarity"] == "POS" else "negative"
            if exp_mode != ion_mode:
                stats["dropped_polarity_mismatch"] += 1
                continue

        fp = P.fingerprint(c_mz, c_it)
        source_id = f"{mgf_p.stem}::fid={blk['feature_id']}"
        obs_key = make_observation_key(source_id, norm["molecule_key"], adduct, fp)
        if obs_key in seen:
            stats["dropped_duplicate_obs_key"] += 1
            continue
        seen.add(obs_key)

        raw_base = float(np.max(blk["its"])) if len(blk["its"]) else 0.0
        rows.append({
            "ingest_lib": INGEST_LIB,
            "normalized_smiles": norm["normalized_smiles"],
            "inchikey": norm["inchikey"],
            "inchikey14": norm["inchikey14"],
            "molecular_formula": norm["molecular_formula"],
            "ionization_mode": ion_mode,
            "instrument_type": INSTRUMENT_TYPE,
            "adduct": adduct,
            "adduct_orig": adduct_orig,
            "precursor_mz": prec_mz,
            "precursor_error_ppm": err_ppm,
            "ms2_mzs": c_mz,
            "ms2_normalized_intensities": c_it,
            "num_peaks": int(len(c_mz)),
            "base_peak_intensity": raw_base,
            "collision_energy_ev": None,
            "collision_energy_orig": "PASEF",
            "collision_energy_orig_units": None,
            "source_id": source_id,
            "licence": LICENCE,
            "instrument_class": INSTRUMENT_CLASS,
            "activation": ACTIVATION,
            "peak_discarded_share": float(discarded),
            "peak_count_raw": int(n_raw),
            "label_flags": "",
            "molecule_key": norm["molecule_key"],
            "observation_key": obs_key,
        })
        stats["kept_spectra"] += 1
    return rows, dict(stats)
