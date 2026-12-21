"""Source adapters: each reads raw files with parsers only (never executing, importing or unpickling data) and yields one
acquisition record per source spectrum, with its locator, structure fields as the source states them, the original
precursor text, adduct, polarity, energy and instrument, the peak list as published and the publisher's processing.

Adapters do no label-aware cleaning: no precursor-agreement check, no adduct inference, no peak filtering. Records
that a later stage cannot use stay in the census with a reason. `new_record` fixes the field set every adapter fills.
"""
from __future__ import annotations

import json
import re

import numpy as np

from clean import adducts as A
from clean import instruments as I

RECORD_FIELDS = {
    "adapter": None, "source_study": None, "source_subcollection": None, "source_record_id": None,
    "raw_file": None, "raw_sha256": None, "raw_member": None, "record_ordinal": None, "locator": None,
    "structure_smiles": None, "structure_inchi": None, "structure_alt": None, "source_inchikey": None, "name": None,
    "precursor_text": None, "precursor_mz": None, "precursor_decimals": None,
    "precursor_origin": "unknown", "precursor_origin_evidence": None,
    "adduct_text": None, "adduct_reported": None, "adduct_origin": "unknown", "adduct_evidence": None,
    "polarity": None, "polarity_evidence": None, "charge": None,
    "instrument_text": None, "instrument_class": "unknown", "activation": "unknown", "activation_flag": None,
    "ms_level": None, "energy_text": None, "energy_ev": None, "energy_units": "unknown", "energy_merged": None,
    "energy_conversion": None, "mz": None, "intensity": None, "n_peaks_raw": 0, "intensity_scale": "unknown",
    "base_peak_raw": None, "publisher_preprocessing": None, "source_flags": "", "selection_dependency": None,
    "challenge_id": None, "duplicate_key": None, "extra": "{}",
}
_NUM = re.compile(r"^\s*[-+]?(\d+)(?:\.(\d*))?(?:[eE][-+]?\d+)?\s*$")
RELATIVE_MAXIMA = (1.0, 100.0, 999.0, 1000.0)


def new_record(**fields) -> dict:
    unknown = set(fields) - set(RECORD_FIELDS)
    if unknown:
        raise KeyError(f"unknown record fields: {sorted(unknown)}")
    rec = {**RECORD_FIELDS, **fields}
    if isinstance(rec["extra"], dict):
        rec["extra"] = json.dumps(rec["extra"], sort_keys=True, default=str)
    return rec


def decimals_of_text(text) -> int | None:
    """Decimals a number was written with, from its original text ('273.1' -> 1, '508.2916' -> 4); None when the text
    is not a plain number."""
    if text is None:
        return None
    m = _NUM.match(str(text))
    if not m or "e" in str(text).lower():
        return None
    return len(m.group(2) or "")


def decimals_of_float(value, cap: int = 6) -> int | None:
    """Decimals of a float with no original text (a parquet value): the smallest k <= cap with round(v, k) == v; None
    when it carries more (full float precision)."""
    if value is None or not np.isfinite(value):
        return None
    for k in range(cap + 1):
        if round(float(value), k) == float(value):
            return k
    return None


def parse_float(text):
    try:
        v = float(str(text).strip().split()[0])
    except (TypeError, ValueError, IndexError):
        return None
    return v if np.isfinite(v) else None


def peaks_fields(peaks) -> dict:
    """mz / intensity arrays as published (sorted by m/z, nothing removed), raw count, intensity scale and raw base
    peak."""
    if peaks is None or len(peaks) == 0:
        return {"mz": np.array([], float), "intensity": np.array([], float), "n_peaks_raw": 0, "intensity_scale": "unknown",
                "base_peak_raw": None}
    pk = np.asarray(peaks, float)
    order = np.argsort(pk[:, 0], kind="stable")
    mz, it = pk[order, 0], pk[order, 1]
    top = float(np.nanmax(it)) if len(it) else None
    scale = "relative" if top is not None and any(abs(top - v) < 1e-6 for v in RELATIVE_MAXIMA) else "absolute"
    return {"mz": mz, "intensity": it, "n_peaks_raw": int(len(mz)), "intensity_scale": scale, "base_peak_raw": top}


def adduct_fields(raw, evidence: str) -> dict:
    """A reported adduct: its original text, its canonical name (or None when it is not an ion of the intact molecule
    under clean.adducts), origin 'reported' when the source stated any adduct text."""
    text = None if raw is None or not str(raw).strip() or str(raw).strip().lower() in ("nan", "none", "n/a") else str(raw).strip()
    canon = A.norm_adduct(text) if text else None
    return {"adduct_text": text, "adduct_reported": canon, "adduct_origin": "reported" if text else "unknown",
            "adduct_evidence": evidence if text else None}


def instrument_fields(text, hint=None, activation_raw=None) -> dict:
    cls = I.instrument_class(text, hint)
    act, flag = I.activation(activation_raw, cls, text)
    if activation_raw and I.activation_excluded(activation_raw):
        act = str(activation_raw).strip().upper()
    return {"instrument_text": text, "instrument_class": cls, "activation": act, "activation_flag": flag}


def polarity_fields(adduct_canon, stated, evidence: str) -> dict:
    """Polarity from the adduct's sign when the adduct is known, else the source's own field; disagreement is kept."""
    from_adduct = A.polarity(adduct_canon) if adduct_canon else None
    if from_adduct and stated and from_adduct != stated:
        return {"polarity": from_adduct, "polarity_evidence": f"adduct_sign;conflicts_with_{evidence}={stated}"}
    if from_adduct:
        return {"polarity": from_adduct, "polarity_evidence": "adduct_sign" + (f";agrees_with_{evidence}" if stated else "")}
    return {"polarity": stated, "polarity_evidence": evidence if stated else None}
