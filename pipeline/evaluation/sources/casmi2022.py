"""CASMI 2022 from the raw per-run MSPs and the challenge key in data/casmi2022/casmi_2022.tgz (MassFormer's copy).

The census unit is a key row (500 rows, 497 structures): its structure, organiser adduct, collection (AnalytiCon or
eMolecules), priority, run, retention time and theoretical precursor m/z. Acquisitions are the MS2 scans the documented
recipe of clean/casmi2022.py locates for the row (same run, 10 ppm of the key's m/z, 0.2 min of its retention time,
scans of at least 10% of the apex's total ion current). That recipe reads the answer key's theoretical m/z and
retention time to find the scans, so every acquisition carries selection_dependency=answer_key_mz_rt_scan_matching;
each scan keeps its own **measured** PRECURSORMZ text, never replaced by the key's theoretical value, which stays in
the judge-side columns. Key rows the recipe cannot match stay in the census and, when eligible, in the denominator with
a failure status. Energies are unknown: the scans' up-to-three rotating fragmentation patterns are not numeric energies.
"""
from __future__ import annotations

import re
import tarfile
from pathlib import Path

from clean import casmi2022 as C
from clean import readers as R
from pipeline.evaluation.sources import (adduct_fields, decimals_of_text, instrument_fields, new_record, parse_float,
                                         peaks_fields)

SELECTION = (f"answer_key_mz_rt_scan_matching: clean/casmi2022.py recipe (ppm={C.PPM}, rt_window_min={C.RT_WINDOW}, "
             f"tic_share={C.TIC_SHARE}) locates scans with the key's theoretical m/z and retention time; "
             "organiser_answer_key_adduct: the query adduct is the key's Adduct column (the organiser's record of the ion, "
             "released with the solutions), given in every view as the competition's test set gives adducts")
KEY_ADDUCT_ORIGIN = "organiser_answer_key"
_SCAN = re.compile(r"scan=(\d+)")


def read(path):
    """(key rows, scans by run, {(run, scan): original PRECURSORMZ text, member}) from the archive, members read in
    memory (never extracted)."""
    key, scans, texts = None, {}, {}
    with tarfile.open(path) as t:
        for member in sorted(t.getmembers(), key=lambda m: m.name):
            if not member.isfile():
                continue
            name = Path(member.name)
            text = t.extractfile(member).read().decode("utf-8", "replace")
            if name.name == C.KEY_MEMBER:
                key = C.parse_key(text)
                key_member = member.name
            elif name.suffix == ".msp" and name.parent.name == "all":
                scans[name.stem] = C.parse_scans(text, name.stem)
                for meta, _ in R.iter_msp(text):
                    m = _SCAN.search(meta.get("COMMENTS", "") or "")
                    texts[(name.stem, int(m.group(1)) if m else None)] = (meta.get("PRECURSORMZ"), member.name)
    if key is None:
        raise ValueError(f"{path}: no {C.KEY_MEMBER}")
    return key, scans, texts, key_member


def challenge_rows(key: list[dict], key_member: str, path, sha256: str) -> list[dict]:
    """One census row per key row: the challenge-defining structure and organiser fields."""
    out = []
    for i, row in enumerate(key):
        add = {**adduct_fields(row["adduct"], "organiser key Adduct column (released with the solutions)"), "adduct_origin": KEY_ADDUCT_ORIGIN}
        out.append({"adapter": "casmi2022", "challenge_id": f"casmi2022:{row['number']}", "acquisition_group": "casmi2022",
                    "source_study": "casmi2022", "source_subcollection": row["collection"], "structure_smiles": row["smiles"] or None,
                    "structure_inchi": None, "source_inchikey": row["inchikey"] or None, "adduct_text": add["adduct_text"],
                    "adduct_reported": add["adduct_reported"], "adduct_origin": add["adduct_origin"], "key_precursor_mz": row["mz"],
                    "raw_file": str(path), "raw_sha256": sha256, "locator": f"{Path(path).name}::{key_member}:row{i}",
                    "flags": "", "extra": {"number": row["number"], "file": row["file"], "rt": row["rt"], "priority": row["priority"],
                                           "collection": row["collection"], "formula": row["formula"], "mass": row["mass"], "mix": row["mix"]}})
    return out


def records(path, sha256: str):
    """(challenge rows, acquisition records, per-row matching summary)."""
    key, scans, texts, key_member = read(path)
    matched, per_row = C.match(key, scans)
    acquisitions = []
    for r in matched:
        text, member = texts.get((r["file"], r["scan"]), (None, None))
        add = {**adduct_fields(r["adduct"], "organiser key Adduct column (released with the solutions)"), "adduct_origin": KEY_ADDUCT_ORIGIN}
        polarity = r["polarity"]
        acquisitions.append(new_record(
            adapter="casmi2022", source_study="casmi2022", source_subcollection=r["collection"],
            source_record_id=f"casmi2022:{r['file']}:{r['scan']}", raw_file=str(path), raw_sha256=sha256, raw_member=member,
            record_ordinal=int(r["scan"]), locator=f"{Path(path).name}::{member}:scan={r['scan']}",
            structure_smiles=r["smiles"] or None, source_inchikey=r["inchikey"] or None, name=None,
            precursor_text=text, precursor_mz=parse_float(text) if text else float(r["scan_mz"]),
            precursor_decimals=decimals_of_text(text), precursor_origin="measured",
            precursor_origin_evidence="the DDA scan's own PRECURSORMZ (Orbitrap); the key's theoretical m/z is kept separately",
            **add, polarity=polarity, polarity_evidence="run file name (posPFP/negPFP)",
            **instrument_fields(C.INSTRUMENT), ms_level=2.0, energy_text=None, energy_ev=None, energy_units="unknown",
            energy_merged=None, energy_conversion="no energy recorded in this copy; rotating scan patterns are not numeric energies",
            **peaks_fields(r["peaks"]), publisher_preprocessing="MassFormer's per-run MSP export of the organiser runs (centroided MS2 scans)",
            selection_dependency=SELECTION, challenge_id=f"casmi2022:{r['number']}",
            extra={"run": r["file"], "scan": r["scan"], "scan_rt": r["scan_rt"], "apex": bool(r["apex"]), "n_kept": r["n_kept"]}))
    return challenge_rows(key, key_member, path, sha256), acquisitions, per_row
