"""Instrument class and activation from free-text instrument strings, and the ionisation filter.

`instrument_class` is one of timsTOF, Orbitrap, QTOF, ion trap, FT-ICR, QQQ, unknown; `activation` is CID, HCD or
unknown (electron and photon activation are excluded upstream). Where a source states neither, the activation is
inferred from the instrument: beam-type instruments (timsTOF, QTOF, QQQ) do CID, ion traps do resonant CID,
Orbitrap instruments are taken as HCD unless the source says CID.
"""
from __future__ import annotations

import re

EXCLUDED_ACTIVATION = ("EAD", "UVPD", "ETD", "ECD", "EID", "IRMPD", "PD", "EIEIO", "OAD")
_ION_EXCLUDED = re.compile(r"^(GC-|.*\b(EI|CI|FI|FD|SI)-)")  # gas chromatography and hard or field ionisation


def ionisation_excluded(instrument_type: str | None) -> bool:
    """True for GC-coupled and EI/CI/FI/FD/SI records (not tandem ESI mass spectra), false for APCI/APPI/ESI/MALDI/FAB."""
    if not isinstance(instrument_type, str):
        return False
    s = instrument_type.strip().upper()
    return bool(_ION_EXCLUDED.match(s)) and not s.startswith(("APCI", "APPI", "LC-APCI", "LC-APPI", "ESI", "LC-ESI", "DI-ESI", "MALDI"))


def instrument_class(text: str | None, hint: str | None = None) -> str:
    """Coarse class of an instrument string; `hint` is the source's own class when the record carries no string."""
    s = (text or "").lower().strip()
    if not s or s in ("nan", "n/a", "none"):
        return hint or "unknown"
    if "tims" in s or s == "tof":  # train's gnps "ToF" rows are timsTOF
        return "timsTOF"
    if any(k in s for k in ("orbitrap", "qft", "itft", "exactive", "exploris", "hybrid ft", "fusion", "id-x", "iq-x", "q-ex", "qehf",
                            "lc-esi-ft", "esi-ft", "hrms-ft", "qit-ft", "lumos", "velos pro orbitrap", "ltq orbitrap", "ltq-orbitrap")):
        return "Orbitrap"
    if any(k in s for k in ("ft-icr", "fticr", "solarix", "apex", "ftms")):
        return "FT-ICR"
    if any(k in s for k in ("qtof", "q-tof", "qto", "zenotof", "tripletof", "triple tof", "impact", "maxis", "synapt", "6530", "6546", "6550",
                            "esi-tof", "lc-esi-tof", "maldi-tof", "ittof", "tof", "xevo g2", "vion", "compact")):
        return "QTOF"
    if any(k in s for k in ("qqq", "quattro", "triple quad", "tsq", "qtrap", "xevo tq", "6460", "6470", "6490")) or re.search(r"(^|-)qq$|-qq\b|esi-qq", s) or s.endswith("-q"):
        return "QQQ"
    if any(k in s for k in ("ion trap", "iontrap", "ltq", "qit", "lcq", "lit", "amazon", "esquire", "velos")) or s.endswith("-it"):
        return "ion trap"
    return hint or "unknown"


_TRAP_HYBRID = re.compile(r"itft|iq-x|id-x|fusion|lumos|tribrid|ltq|velos|orbitrap elite|orbitrap xl", re.I)


def activation(raw: str | None, cls: str, instrument: str | None = None) -> tuple[str, str | None]:
    """(activation, flag): the source's activation normalised to CID/HCD/unknown, else inferred from the class;
    the flag marks ion-trap CID (a stated CID on an ion trap or on a Thermo trap-Orbitrap hybrid such as the IQ-X),
    which fragments differently from beam-type CID."""
    s = (raw or "").strip().upper()
    if s in ("HCD", "HCD (NCE)", "BEAM-TYPE CID", "CID (BEAM)"):
        act = "HCD" if s.startswith("HCD") else "CID"
    elif s in ("CID", "CAD", "COLLISION-INDUCED DISSOCIATION", "LOW-ENERGY CID", "LOW ENERGY CID", "IN-SOURCE CID"):
        act = "CID"
    elif s:
        act = "unknown"
    elif cls in ("timsTOF", "QTOF", "QQQ", "ion trap"):
        act = "CID"
    elif cls == "Orbitrap":
        act = "HCD"
    else:
        act = "unknown"
    trap = cls == "ion trap" or (cls == "Orbitrap" and bool(s) and bool(_TRAP_HYBRID.search(instrument or "")))
    return act, ("ion_trap_cid" if act == "CID" and trap else None)


def activation_excluded(raw: str | None) -> bool:
    """True when the source names a non-collisional activation."""
    s = (raw or "").strip().upper()
    return any(s == x or s.startswith(x + " ") or s.startswith(x + "/") for x in EXCLUDED_ACTIVATION)
