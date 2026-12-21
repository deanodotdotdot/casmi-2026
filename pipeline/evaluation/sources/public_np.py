"""Public natural-product source collections, exactly the design's and the six-source audit's list:

  MoNA Vaniya-Fiehn NP, HCD NP, Alkaloids QE pos/neg, TOF alkaloids pos/neg  (data/mona_natural_products/*-msp.zip)
  BOKU flavonoids and prenylated flavonoids                                  (data/boku_flavonoids/in-house_MSMS_library.mgf)
  MassBank 2026.03 CyanoMetDB records MSBNK-EAWAG-EC*, -ED*, MSBNK-MLU-ED*    (data/massbank_2026.03/MassBank_NISTformat.msp)
  Tuebingen natural-product collection                                      (data/gnps_small_libraries/TUEBINGEN-...mgf)
  CEMBIO merged oxylipin library                                            (data/cembio_oxylipins/MSMS_libraries.zip member)

Every record is kept, whatever its level, activation or label, so the census accounts for all of them. The source study
is the originating collection (MoNA library, MassBank accession series, CEMBIO SOURCE_LIBRARY), not the host. Source
record ids follow the cleaned library's (clean/sources.py) so query acquisitions can be matched to their reference rows.
Precursor origins: BOKU's PEPMASS is calculated (other_data.md, BOKU catalog entry); the others do not document theirs
(unknown; a judge-side diagnostic may mark individual values suspected_calculated). Every structure field a record
carries is kept (MoNA's submitted and computed SMILES/InChI), so their agreement can be checked at enrollment.
"""
from __future__ import annotations

import csv
import io
import re
import zipfile
from pathlib import Path

import numpy as np

from clean import energy as E
from clean import readers as R
from pipeline.evaluation.sources import (adduct_fields, decimals_of_text, instrument_fields, new_record, parse_float,
                                         peaks_fields, polarity_fields)

MONA = {  # export name -> (study id, instrument class hint, energy rule of clean/sources.py)
    "Vaniya-Fiehn_Natural_Products_Library": ("mona:Vaniya-Fiehn_Natural_Products_Library", None, "vfnpl"),
    "HCD_natural_product_library": ("mona:HCD_natural_product_library", "Orbitrap", "none"),
    "Alkaloids_QE_pos": ("mona:Alkaloids_QE", "Orbitrap", "none"),
    "Alkaloids_QE_neg": ("mona:Alkaloids_QE", "Orbitrap", "none"),
    "TOF_alkaloids_pos": ("mona:TOF_alkaloids", "QTOF", "none"),
    "TOF_alkaloids_neg": ("mona:TOF_alkaloids", "QTOF", "none"),
}
CYANOMETDB = re.compile(r"MSBNK-(EAWAG-E[CD]|MLU-ED)")
# MassBank's EAWAG EC and ED series hold the same CyanoMetDB acquisitions under one accession number each (984 of the
# 1,010 EC records have an ED record of the same accession, structure, precursor text and instrument): one study.
EAWAG_PAIRED = ("MSBNK-EAWAG-EC", "MSBNK-EAWAG-ED")
EAWAG_STUDY = "massbank:MSBNK-EAWAG-EC/ED"
_STRUCT = re.compile(r'"(computed )?(SMILES|InChI)=([^"]+)"')
_PEAK = re.compile(r"([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)[\s:]+([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)")


def iter_msp_stream(lines, keep=lambda meta: True):
    """NIST-style MSP records from an iterator of text lines: (ordinal, meta, peaks or None); peaks are parsed only for
    records `keep` accepts. Repeated Comments/Synon lines are joined as clean.readers.iter_msp joins them."""
    meta, ordinal = {}, 0
    lines = iter(lines)
    for raw in lines:
        line = raw.rstrip("\n")
        low = line.lower()
        if low.startswith("num peaks") or low.startswith("num_peaks"):
            n = int(re.search(r"(\d+)", line).group(1))
            body = [next(lines, "") for _ in range(n)]
            peaks = None
            if keep(meta):
                pairs = [(float(a), float(b)) for text in body for a, b in _PEAK.findall(text)]
                peaks = np.array(pairs, float) if pairs else None
            yield ordinal, meta, peaks
            meta, ordinal = {}, ordinal + 1
        elif ":" in line:
            k, _, v = line.partition(":")
            k = k.strip().upper()
            if k in meta and k in ("SYNON", "COMMENTS", "COMMENT"):
                meta[k] += " | " + v.strip()
            else:
                meta[k] = v.strip()


def _structures(meta: dict) -> tuple[str | None, str | None, list[str]]:
    """(primary SMILES, InChI, every other structure string of the record): the submitter's fields first, then MoNA's
    computed ones from Comments."""
    f = R.msp_fields(meta)
    found = [(bool(c), kind, s.strip()) for c, kind, s in _STRUCT.findall(meta.get("COMMENTS", "") or "")]
    alts = []
    for computed, kind, s in found:
        if s and s not in (f["smiles"], f["inchi"]) and s not in alts:
            alts.append(s)
    return f["smiles"], f["inchi"], alts


def _msp_record(adapter, study, sub, path, sha, member, ordinal, meta, peaks, hint, energy_rule, source_id):
    f = R.msp_fields(meta)
    smiles, inchi, alts = _structures(meta)
    add = adduct_fields(meta.get("PRECURSOR_TYPE") or meta.get("PRECURSORTYPE") or meta.get("ADDUCT"), "PRECURSOR_TYPE field")
    pm_text = meta.get("PRECURSORMZ") or meta.get("PRECURSOR_MZ")
    pm = parse_float(pm_text)
    z = 1
    ev, units = E.parse(f["ce"], energy_rule, pm, z, f["instrument"]) if f["ce"] else (None, "unknown")
    inst_text = "; ".join(x for x in (meta.get("INSTRUMENT_TYPE"), meta.get("INSTRUMENT")) if x) or None
    return new_record(
        adapter=adapter, source_study=study, source_subcollection=sub, source_record_id=source_id, raw_file=str(path), raw_sha256=sha,
        raw_member=member, record_ordinal=ordinal, locator=f"{Path(path).name}{'::' + member if member else ''}:{ordinal}",
        structure_smiles=smiles, structure_inchi=inchi, structure_alt="\n".join(alts) or None, source_inchikey=f["inchikey"], name=f["name"],
        precursor_text=pm_text, precursor_mz=pm, precursor_decimals=decimals_of_text(pm_text),
        precursor_origin="unknown", precursor_origin_evidence="not documented by the source",
        **add, **polarity_fields(add["adduct_reported"], f["polarity"], "ION_MODE"), charge=None,
        **instrument_fields(inst_text, hint, f["activation"]), ms_level=f["ms_level"],
        energy_text=f["ce"], energy_ev=ev, energy_units=units, energy_merged=(len(ev) > 1) if ev else None,
        energy_conversion=f"clean.energy rule {energy_rule!r}", **peaks_fields(peaks),
        publisher_preprocessing="MoNA/MassBank MSP export as published (peak lists as deposited; MoNA computed structures in Comments)",
        extra={k: meta.get(k) for k in ("DB#", "SPECTRUM_TYPE", "FORMULA", "EXACTMASS", "INSTRUMENT_TYPE", "INSTRUMENT", "COLLISION_ENERGY") if meta.get(k)})


def mona_records(path, sha256: str, export: str):
    study, hint, rule = MONA[export]
    with zipfile.ZipFile(path) as z:
        members = [n for n in z.namelist() if n.endswith(".msp")]
        if len(members) != 1:
            raise ValueError(f"expected one MSP member in {path}")
        with z.open(members[0]) as fh, io.TextIOWrapper(fh, encoding="utf-8", errors="replace") as text:
            for ordinal, meta, peaks in iter_msp_stream(text):
                db = meta.get("DB#") or f"{export}:{ordinal}"
                sub = export
                if export.startswith("Vaniya"):
                    m = re.match(r"(VF-NPL-[A-Za-z]+)", db)
                    sub = m.group(1) if m else "VF-NPL-other"
                yield _msp_record("mona", study, sub, path, sha256, members[0], ordinal, meta, peaks, hint, rule, db)


def cyanometdb_records(path, sha256: str):
    with open(path, encoding="utf-8", errors="replace") as text:
        for ordinal, meta, peaks in iter_msp_stream(text, keep=lambda m: bool(CYANOMETDB.match(m.get("DB#", "")))):
            db = meta.get("DB#", "")
            m = CYANOMETDB.match(db)
            if not m:
                continue
            series = "MSBNK-" + m.group(1)
            rec = _msp_record("massbank_cyanometdb", EAWAG_STUDY if series in EAWAG_PAIRED else f"massbank:{series}", series, path, sha256, None,
                              ordinal, meta, peaks, None, "general", db)
            acc = re.match(r"MSBNK-EAWAG-E[CD](\d+)$", db)
            if acc:  # EC and ED records of one accession: one acquisition processed twice (same metadata, slightly different peak lists)
                rec["duplicate_key"] = "|".join(["MSBNK-EAWAG-EC/ED", acc.group(1), str(rec["precursor_text"]), str(rec["adduct_text"]),
                                                 str(rec["energy_text"]), str(rec["source_inchikey"])])
            yield rec


def _mgf_record(adapter, study, sub, path, sha, member, ordinal, meta, peaks, source_id, energy_rule, precursor_origin,
                origin_evidence, flags, preprocessing):
    f = R.mgf_fields(meta)
    pm_text = meta.get("PRECURSOR_MZ") or meta.get("PEPMASS")
    pm_text = pm_text.split()[0] if pm_text else pm_text
    pm = parse_float(pm_text)
    add_raw = meta.get("ADDUCT") or meta.get("PRECURSOR_TYPE")
    add = adduct_fields(add_raw or R.adduct_from_name(R._clean(meta.get("NAME"))),
                        "ADDUCT field" if add_raw else "adduct at the tail of the GNPS NAME")
    ev, units = E.parse(f["ce"], energy_rule, pm, 1, f["instrument"]) if f["ce"] else (None, "unknown")
    smiles, inchi = f["smiles"], f["inchi"]
    return new_record(
        adapter=adapter, source_study=study, source_subcollection=sub, source_record_id=source_id, raw_file=str(path), raw_sha256=sha,
        raw_member=member, record_ordinal=ordinal, locator=f"{Path(path).name}{'::' + member if member else ''}:{ordinal}",
        structure_smiles=smiles, structure_inchi=inchi, source_inchikey=f["inchikey"], name=f["name"],
        precursor_text=pm_text, precursor_mz=pm, precursor_decimals=decimals_of_text(pm_text),
        precursor_origin=precursor_origin, precursor_origin_evidence=origin_evidence,
        **add, **polarity_fields(add["adduct_reported"], f["polarity"], "IONMODE"), charge=meta.get("CHARGE"),
        **instrument_fields(f["instrument"], None, f["activation"]), ms_level=f["ms_level"],
        energy_text=f["ce"], energy_ev=ev, energy_units=units, energy_merged=(len(ev) > 1) if ev else None,
        energy_conversion=f"clean.energy rule {energy_rule!r}", **peaks_fields(peaks), publisher_preprocessing=preprocessing,
        source_flags=",".join(sorted(flags)), extra={k: meta.get(k) for k in (
            "COMMENT", "COMPOUND_CLASS", "FILENAME", "SCANS", "RTINSECONDS", "LIBRARYQUALITY", "SPECTYPE", "QUALITY_CHIMERIC",
            "OTHER_MATCHED_COMPOUNDS_NAMES", "FEATURE_ID", "SOURCE_LIBRARY", "DATASET_ID", "MS_RESOLUTION", "FRAGMENTATION_METHOD") if meta.get(k)})


def boku_records(path, sha256: str):
    text = R.read_text(Path(path))
    for ordinal, (meta, peaks) in enumerate(R.iter_mgf(text)):
        comment = meta.get("COMMENT", "") or ""
        m = re.search(r"CONFIDENCE\s+([^;]+)", comment)
        flags = set()
        conf = (m.group(1).strip().lower() if m else "")
        flags.add("label_isolate_nmr" if "isolated" in conf else ("label_commercial_standard" if conf else "label_confidence_unstated"))
        yield _mgf_record("boku", "boku_flavonoids", (meta.get("INSTRUMENT", "") or "").split(";")[-1].strip() or "unknown",
                          path, sha256, None, ordinal, meta, peaks, meta.get("FEATURE_ID") or f"boku:{ordinal}", "ev",
                          "calculated", "BOKU PEPMASS is calculated from the structure (other_data.md, BOKU catalog entry; RMassBank)",
                          flags, "RMassBank 3.11.1 processing (recalibrated on assigned fragments and MS1; N2/O peaks re-added)")


def tuebingen_records(path, sha256: str):
    text = R.read_text(Path(path))
    for ordinal, (meta, peaks) in enumerate(R.iter_mgf(text)):
        flags = set()
        if "pool" in (meta.get("FILENAME", "") or "").lower():
            flags.add("pooled_standard_injection")
        yield _mgf_record("tuebingen", "gnps:TUEBINGEN-NATURAL-PRODUCT-COLLECTION", "TUEBINGEN-NATURAL-PRODUCT-COLLECTION", path, sha256,
                          None, ordinal, meta, peaks, meta.get("SPECTRUMID") or f"{Path(path).stem}:{ordinal}", "none", "unknown",
                          "GNPS deposit; precursor origin not documented", flags, "GNPS library deposit as exported by GNPS2")


def cembio_chimeric(zip_path) -> dict:
    """(SOURCE_LIBRARY, NAME, PEPMASS to 3 decimals) -> QUALITY_CHIMERIC from merged_library.csv (clean/sources.py's key)."""
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        text = z.open("MSMS_libraries/merged_library.csv").read().decode("utf-8", "replace")
    for row in csv.DictReader(io.StringIO(text)):
        q = (row.get("QUALITY_CHIMERIC") or "").strip()
        if q:
            try:
                out[(row.get("SOURCE_LIBRARY", "").strip(), row.get("NAME", "").strip(), round(float(row.get("PEPMASS") or 0), 3))] = q
            except ValueError:
                continue
    return out


def cembio_records(path, sha256: str):
    member = "MSMS_libraries/merged_library.mgf"
    text = R.read_text(Path(path), member)
    side = cembio_chimeric(path)
    for ordinal, (meta, peaks) in enumerate(R.iter_mgf(text)):
        lib = (meta.get("SOURCE_LIBRARY") or "unknown").strip()
        flags = set()
        q = meta.get("QUALITY_CHIMERIC") or side.get((lib, (meta.get("NAME") or "").strip(), round(parse_float(meta.get("PEPMASS")) or 0, 3)))
        if q and q != "PASSED":
            flags.add("chimeric")
        if meta.get("OTHER_MATCHED_COMPOUNDS"):
            flags.add("isomers_unresolved")
        if meta.get("SPECTYPE") == "SAME_ENERGY" or (meta.get("NUM_SCANS") or "1") not in ("1", ""):
            flags.add("merged_scans")
        sid = f"{meta.get('SOURCE_LIBRARY', 'cembio')}:{meta.get('SPECTRUM_ID') or meta.get('SPECTRUMID') or meta.get('FEATURE_ID') or ordinal}"
        yield _mgf_record("cembio", f"cembio:{lib}", lib, path, sha256, member, ordinal, meta, peaks, sid, "cembio", "unknown",
                          "not documented; instrument names do not establish a measured precursor", flags,
                          "CEMBIO merged IIMN library (MZmine/IIMN feature spectra and LIPID MAPS standard spectra)")
