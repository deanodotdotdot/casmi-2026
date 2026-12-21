"""CASMI 2017 from the recovered organiser files (data/casmi2017/SOURCE.md), two acquisition groups kept apart:

  casmi2017_manual_001_045   challenges 1-45: Waters SYNAPT QTOF, plant/endogenous/NP-analogue compounds, one MS/MS
                             spectrum and one MS1 spectrum each; the MS/MS MGFs leave PEPMASS blank and the archive
                             summary rounds the precursor to one decimal
  casmi2017_mse_046_243      challenges 46-243: Waters HDMS SYNAPT QTOF in MSE mode, PEPMASS populated (4 decimals)

The census unit is a challenge (243), from CASMI-solutions.csv; acquisitions are the challenge MS/MS spectra. The
corrected releases (MS1 29 and 42 of 20170522, MS/MS 15 of 20170908) are what the archives hold; challenge 15 keeps
its flag `original_contest_excluded`; the six stale summary peak counts are flagged, never rewritten. Adducts are not
supplied by the source for either group (unknown); polarity comes from each MS/MS MGF's CHARGE sign, cross-checked
against both summaries and the MS1 file: when they conflict (challenge 30) the polarity is left unresolved and flagged.
Challenges 46-243's PEPMASS origin is not documented (unknown); the judge-side diagnostic shows whether it equals the
answer's theoretical m/z.

Precursor extraction for challenges 1-45 (extract_ms1_precursor) reads only query-side inputs: the challenge's MS1
peaks, the summary's rounded PRECURSOR_MZ and the charge. Candidates are the MS1 peaks inside the rounding interval
(summary +- 0.05 Da, plus 0.5 mDa of float slack); a candidate with a peak 1.00336/z Da below it (+-0.01 Da) is an
isotope, not a monoisotopic ion. Exactly one monoisotopic candidate resolves the precursor; none or several leave it
unresolved (the acquisition then has no standard query precursor). Intensity is not used to choose. The MS/MS
spectrum's residual precursor peak within 0.01 Da is recorded as supporting evidence only.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from pathlib import Path

import numpy as np

from pipeline.evaluation.sources import decimals_of_text, instrument_fields, new_record, parse_float, peaks_fields

ARCHIVES = {"ms1_001_045": "challenges-001-045-ms-mgf-20170908.zip", "ms2_001_045": "challenges-001-045-msms-mgf-20170908.zip",
            "ms2_046_243": "challenges-046-243-msms-mgf-20170522.zip"}
SOLUTIONS = "CASMI-solutions.csv"
SUMMARY_1_45 = "Chal1to45Summary.csv"
GROUP = {True: "casmi2017_manual_001_045", False: "casmi2017_mse_046_243"}
CORRECTED = {29: "ms1_corrected_20170522", 42: "ms1_corrected_20170522", 15: "ms2_corrected_20170908"}
EXCLUDED_FROM_CONTEST = {15}
ISOTOPE_SPACING = 1.003355
ROUNDING_HALF = 0.05
SLACK = 0.0005
ISOTOPE_TOL = 0.01
MS2_RESIDUAL_TOL = 0.01
MSE_ENERGY = {"positive": ("MSE high-energy function 10-30 eV ramp", [10.0, 30.0]),
              "negative": ("MSE high-energy function 15-35 eV ramp", [15.0, 35.0])}


def read_mgf(text: str) -> tuple[dict, np.ndarray]:
    """One challenge spectrum: header fields (KEY=value) and peaks. A blank PEPMASS stays blank."""
    meta, peaks, active = {}, [], False
    for line in text.splitlines():
        s = line.strip()
        if s == "BEGIN IONS":
            active = True
        elif s == "END IONS":
            active = False
        elif "=" in s and not s[:1].isdigit():
            k, v = s.split("=", 1)
            meta[k.strip().upper()] = v.strip()
        elif active and s and not s.startswith("#"):
            a, b = s.split()[:2]
            peaks.append((float(a), float(b)))
    return meta, np.array(peaks, float) if peaks else np.zeros((0, 2))


def charge_sign(text) -> tuple[str | None, int | None]:
    """('positive' | 'negative', |z|) from an MGF CHARGE written '1+', '1-', '+1' or '-1'."""
    s = str(text or "").strip()
    m = re.match(r"^(\d+)\s*([+-])$", s) or re.match(r"^([+-])\s*(\d+)$", s)
    if not m:
        return None, None
    digits, sign = (m.group(1), m.group(2)) if m.group(1).isdigit() else (m.group(2), m.group(1))
    return ("positive" if sign == "+" else "negative"), int(digits)


def extract_ms1_precursor(ms1: np.ndarray, rounded: float, charge: int = 1) -> dict:
    """Answer-blind precursor from an MS1 spectrum and a one-decimal summary value (module docstring)."""
    z = max(1, int(charge or 1))
    lo, hi = rounded - ROUNDING_HALF - SLACK, rounded + ROUNDING_HALF + SLACK
    mz = ms1[:, 0] if len(ms1) else np.array([])
    cands = [float(m) for m in mz if lo <= m <= hi]
    mono = [c for c in cands if not np.any(np.abs(mz - (c - ISOTOPE_SPACING / z)) <= ISOTOPE_TOL)]
    out = {"window_lo": lo, "window_hi": hi, "n_candidates": len(cands), "n_monoisotopic": len(mono),
           "candidates": ";".join(f"{c:.4f}" for c in cands)}
    if len(mono) == 1:
        has_m1 = bool(np.any(np.abs(mz - (mono[0] + ISOTOPE_SPACING / z)) <= ISOTOPE_TOL))
        return {**out, "status": "resolved_unique_monoisotopic_in_rounded_window", "precursor_mz": mono[0], "isotope_m_plus_1_seen": has_m1}
    return {**out, "status": "unresolved_no_candidate" if not mono else "unresolved_ambiguous", "precursor_mz": None,
            "isotope_m_plus_1_seen": None}


def _zip_members(path) -> dict:
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError(f"CRC failure in {path}")
        return {n: z.read(n) for n in z.namelist()}


def _summary(members: dict) -> dict:
    name = next(n for n in members if n.endswith(".csv"))
    return {r["challengename"]: r for r in csv.DictReader(io.StringIO(members[name].decode()), delimiter="\t")}


def records(directory: Path, hashes: dict):
    """(challenge rows, acquisition records, extraction table) from the CASMI 2017 directory; `hashes` maps file name to
    sha256."""
    d = Path(directory)
    sol = list(csv.DictReader((d / SOLUTIONS).open(encoding="utf-8", errors="replace")))
    meta45 = {int(r["ChalNo"]): r for r in csv.DictReader((d / SUMMARY_1_45).open(encoding="utf-8", errors="replace"))}
    arch = {k: _zip_members(d / v) for k, v in ARCHIVES.items()}
    summaries = {k: _summary(v) for k, v in arch.items()}
    challenges, acquisitions, extraction = [], [], []
    for i, r in enumerate(sol):
        number = int(r["Challenge"].removeprefix("challenge-"))
        first = number <= 45
        group = GROUP[first]
        smiles = r["SMILES"].strip().removesuffix("\\t").strip()
        flags = []
        if number in EXCLUDED_FROM_CONTEST:
            flags.append("original_contest_excluded")
        if number in CORRECTED:
            flags.append(CORRECTED[number])
        challenges.append({"adapter": "casmi2017", "challenge_id": f"casmi2017:{number}", "acquisition_group": group, "source_study": group,
                           "source_subcollection": group, "structure_smiles": smiles or None, "structure_inchi": r["InChI"].strip() or None,
                           "source_inchikey": r["InChIkey"].strip() or None, "adduct_text": None, "adduct_reported": None, "adduct_origin": "unknown",
                           "key_precursor_mz": None, "raw_file": str(d / SOLUTIONS), "raw_sha256": hashes[SOLUTIONS], "locator": f"{SOLUTIONS}:row{i}",
                           "flags": ",".join(flags), "extra": {"number": number, "pubchem_cid_2017": r.get("PubChem CID"),
                                                               "smiles_tab_suffix_removed": r["SMILES"].strip().endswith("\\t")}})
        key = "ms2_001_045" if first else "ms2_046_243"
        member = f"casmi2017/challenge-{number:03d}-msms.mgf"
        raw = arch[key][member]
        meta, peaks = read_mgf(raw.decode())
        pol_mgf, z = charge_sign(meta.get("CHARGE"))
        summ = summaries[key][f"challenge-{number:03d}"]
        pol_summary = {"POSITIVE": "positive", "NEGATIVE": "negative"}.get(summ["ION_MODE"].strip().upper())
        pol_meta = pol_ms1 = None
        evidence = ["msms_mgf_charge_sign"]
        if first:
            pol_meta = {"pos": "positive", "neg": "negative"}.get(meta45[number]["ESI Mode"].strip().lower())
            pol_ms1 = charge_sign(read_mgf(arch["ms1_001_045"][f"casmi2017/challenge-{number:03d}-ms.mgf"].decode())[0].get("CHARGE"))[0]
        conflicts = [n for n, p in (("archive_summary_ION_MODE", pol_summary), ("Chal1to45Summary_ESI_Mode", pol_meta),
                                    ("ms1_mgf_charge_sign", pol_ms1)) if p and p != pol_mgf]
        polarity = pol_mgf
        if conflicts:  # conflicting source fields leave the polarity unresolved; no field is preferred over another
            flags.append("polarity_conflict:" + "+".join(conflicts))
            evidence.append("conflicts_with_" + "+".join(conflicts) + ";unresolved")
            polarity = None
        n_peaks_summary = int(summ["nPeaks"])
        if n_peaks_summary != len(peaks):
            flags.append(f"stale_summary_peak_count:{n_peaks_summary}_vs_{len(peaks)}")
        pep = (meta.get("PEPMASS") or "").split()
        pep_text = pep[0] if pep else None
        ext = None
        if first:
            ms1_member = f"casmi2017/challenge-{number:03d}-ms.mgf"
            ms1_meta, ms1 = read_mgf(arch["ms1_001_045"][ms1_member].decode())
            _, z1 = charge_sign(ms1_meta.get("CHARGE"))
            rounded = float(summ["PRECURSOR_MZ"])
            ext = extract_ms1_precursor(ms1, rounded, z1 or 1)
            res = None
            if ext["precursor_mz"] is not None and len(peaks):
                near = peaks[np.abs(peaks[:, 0] - ext["precursor_mz"]) <= MS2_RESIDUAL_TOL]
                res = float(near[np.argmax(near[:, 1]), 0]) if len(near) else None
            extraction.append({"challenge_id": f"casmi2017:{number}", "summary_rounded_precursor_mz": rounded, "ms1_member": ms1_member,
                               "ms1_member_sha256": hashlib.sha256(arch["ms1_001_045"][ms1_member]).hexdigest(),
                               "ms1_n_peaks": int(len(ms1)), "ms1_charge": ms1_meta.get("CHARGE"), **ext, "ms2_residual_precursor_mz": res,
                               "selected_is_ms1_base_peak": bool(ext["precursor_mz"] is not None and len(ms1) and
                                                                 abs(ms1[np.argmax(ms1[:, 1]), 0] - ext["precursor_mz"]) < 1e-9)})
            # The query precursor is the MS1 peak, written with the MS1 file's four decimals.
            pm = ext["precursor_mz"]
            pm_text = (f"{pm:.4f}" if pm is not None else None)
            origin = "measured" if pm is not None else "unknown"
            origin_ev = (f"extracted from the challenge MS1 spectrum ({ext['status']}); the MGF PEPMASS is blank and the summary "
                         f"value {rounded} is rounded to one decimal") if pm is not None else f"unresolved: {ext['status']}"
            energy_text = meta45[number]["CollisionEnergy(eV)"].strip()
            ev = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", energy_text)] or None
            energy_merged = False
            conversion = "Chal1to45Summary CollisionEnergy(eV); 'a-b ramp' as [a, b] (train's ramp convention), a ramp is not a merged spectrum"
            rt = meta45[number]["RT"]
        else:
            pm_text = pep_text
            pm = parse_float(pep_text)
            origin = "unknown"
            origin_ev = ("PEPMASS as published (4 decimals); the organiser page describes measured MSE data (<6 ppm) but does not say "
                         "whether PEPMASS is the measured or the theoretical ion m/z, so the origin is left to the judge-side diagnostic")
            energy_text, ev = MSE_ENERGY.get(pol_mgf, (None, None))
            energy_merged = False
            conversion = "organiser page: MSE high-energy function ramp (polarity-specific); ramp endpoints as [a, b]"
            rt = meta.get("RTINSECONDS")
        acquisitions.append(new_record(
            adapter="casmi2017", source_study=group, source_subcollection=group, source_record_id=f"casmi2017:{number}",
            raw_file=str(d / ARCHIVES[key]), raw_sha256=hashes[ARCHIVES[key]], raw_member=member, record_ordinal=number,
            locator=f"{ARCHIVES[key]}::{member}", structure_smiles=smiles or None, structure_inchi=r["InChI"].strip() or None,
            source_inchikey=r["InChIkey"].strip() or None, name=None, precursor_text=pm_text, precursor_mz=pm,
            precursor_decimals=decimals_of_text(pm_text), precursor_origin=origin, precursor_origin_evidence=origin_ev,
            adduct_text=None, adduct_reported=None, adduct_origin="unknown",
            adduct_evidence="source supplies no ion species (challenges 46-243 page: 'ion species are not specified'; 1-45: some compounds permanently charged)",
            polarity=polarity, polarity_evidence=";".join(evidence), charge=meta.get("CHARGE"),
            **instrument_fields(meta.get("SOURCE_INSTRUMENT") or "LC-ESI-QTOF", "QTOF", meta.get("ACTIVATION")), ms_level=2.0,
            energy_text=energy_text, energy_ev=ev, energy_units="eV" if ev else "unknown", energy_merged=energy_merged if ev else None,
            energy_conversion=conversion, **peaks_fields(peaks),
            publisher_preprocessing="organiser MGF (centroided peak list as released; corrected releases where listed)",
            source_flags=",".join(flags), challenge_id=f"casmi2017:{number}",
            extra={"rt": rt, "summary_ion_mode": summ["ION_MODE"], "summary_precursor_mz": summ["PRECURSOR_MZ"],
                   "summary_n_peaks": n_peaks_summary, "description": meta45[number]["Description"] if first else None,
                   "method": meta45[number]["Method"] if first else "MSE", "pepmass_field": meta.get("PEPMASS", ""),
                   "member_sha256": hashlib.sha256(raw).hexdigest()}))
    return challenges, acquisitions, extraction
