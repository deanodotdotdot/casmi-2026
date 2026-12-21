"""Collision-energy strings -> (list of eV values or None, units), following train's conventions:
units are `eV`, `V`, `NCE` or `unknown`; eV and V values are stored as given; NCE converts as
eV = NCE x precursor m/z / 500 x charge factor (1.00 / 0.90 / 0.85 / 0.80 / 0.75 for 1+ to 5+), one decimal;
`a-b` ramps become [a, b]; comma lists become lists; a number without units stays unknown with a null list.

Each source names one of the rules below (docs/handoff/cleaning_handoff.md section 6).
"""
from __future__ import annotations

import re

CHARGE_FACTOR = {1: 1.0, 2: 0.9, 3: 0.85, 4: 0.8}
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def nce_to_ev(nce: float, mz: float, z: int = 1) -> float:
    """Thermo's normalised collision energy in eV, as train stores it."""
    return round(abs(nce) * mz / 500.0 * CHARGE_FACTOR.get(max(1, abs(z)), 0.75), 1)


def _numbers(s: str) -> list[float]:
    return [abs(float(x)) for x in _NUM.findall(s)]


def _units_from_text(s: str) -> str | None:
    low = s.lower()
    if "nce" in low or "%" in low or "nominal" in low or "hcd" in low:
        return "NCE"
    if "kv" in low:
        return None  # an acceleration voltage, not a collision energy
    if "ev" in low:
        return "eV"
    if re.search(r"\bv\b", low):
        return "V"
    return "unknown"


def parse(raw, rule: str, mz: float | None, z: int = 1, instrument: str | None = None):
    """(eV list or None, units) for a raw collision-energy string under a named rule."""
    if raw is None or not str(raw).strip():
        return None, "unknown"
    s = str(raw).strip()
    if rule == "none":
        return None, "unknown"
    if rule == "general":  # MassBank: units from the text, a bare number keeps unknown units
        units = _units_from_text(s)
        if units is None or " or " in s.lower():
            return None, "unknown"
    elif rule == "ev":  # BOKU "10 eV (absolute)", CBIO "7", MetaboBASE "10", MultiMS2 "[20.0]"
        units = "eV"
    elif rule == "v":  # ExpoLib "[40.0]"
        units = "V"
    elif rule == "nce":  # Utrecht "30.0", N-acyl dipeptides "48.3333", Snyder "NCE25"
        units = "NCE"
    elif rule == "vfnpl":  # "10 V" (QTOF), "35HCD" (Q Exactive, NCE), bare "35" on the LTQ: unknown
        units = "V" if re.search(r"\bV\b", s) else ("NCE" if "HCD" in s.upper() else "unknown")
    elif rule == "cembio":  # per record: "[20.0]" and "20" on the Agilent QTOF are eV; "30eV"; "30", "35,45,55" and "20–40–60%" on Orbitraps are NCE
        inst = (instrument or "").lower()
        units = "eV" if ("ev" in s.lower() or "agilent" in inst or "qtof" in inst) else "NCE"
    else:
        raise ValueError(f"unknown energy rule {rule!r}")
    nums = _numbers(s)
    if not nums or all(n == 0 for n in nums):
        return None, "unknown"
    if units == "unknown":
        return None, "unknown"
    if units == "NCE":
        if not mz:
            return None, "NCE"
        return [nce_to_ev(n, mz, z) for n in nums], "NCE"
    return [float(n) for n in nums], units


def bucket(ev_list, step: float = 5.0):
    """Energies rounded to `step` eV as a sorted tuple, or 'unknown'; the energy part of the observation key."""
    if ev_list is None or len(ev_list) == 0:
        return "unknown"
    return tuple(sorted(int(round(float(v) / step)) * int(step) for v in ev_list))
