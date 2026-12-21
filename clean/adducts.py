"""Adduct vocabulary: train's canonical notation with exact ion masses, the spellings met in the sources, the
precursor arithmetic, and adduct inference for sources that give only a precursor m/z.

An adduct is kept only when it is an ion of the intact molecule (protonation, metal or anion attachment, water loss
with a proton, dimers). In-source products (`[M-CH3]-`, `[M+O+H]+`), solvent clusters (`[M+ACN+H]+`,
`[M+CH3COONa-H]-`), dual labels (`[M+CH3COO]-/[M-CH3]-`) and impossible labels (`[M+Na-H]+`) map to None and the
record is dropped: the molecule that produced the spectrum is not the labelled one.
"""
from __future__ import annotations

import re

PROTON, ELECTRON = 1.007276, 0.000549
NH4, NA, K, LI = 18.033823, 22.989218, 38.963158, 7.015455
CL, BR = 34.969402, 78.918886
CA = 39.961493  # 40Ca minus two electrons
H2O, HCOOH, CH3COOH, TFA = 18.010565, 46.005479, 60.021129, 113.992864

ADDUCTS: dict[str, tuple[int, int, float]] = {  # canonical name -> (charge, n_M, shift); m/z = (n_M * M + shift) / |charge|
    # the ten test adducts
    "[M+H]+": (1, 1, PROTON), "[M+NH4]+": (1, 1, NH4), "[M-H2O+H]+": (1, 1, PROTON - H2O), "[M-2H2O+H]+": (1, 1, PROTON - 2 * H2O),
    "[M+Na]+": (1, 1, NA), "[M+K]+": (1, 1, K), "[M-H]-": (-1, 1, -PROTON), "[M-H2O-H]-": (-1, 1, -PROTON - H2O),
    "[M+CH2O2-H]-": (-1, 1, HCOOH - PROTON), "[M+Cl]-": (-1, 1, CL),
    # the rest of train's vocabulary that is an ion of the intact molecule (README.md table, then the extension)
    "[2M+H]+": (1, 2, PROTON), "[2M+Na]+": (1, 2, NA), "[2M-H]-": (-1, 2, -PROTON), "[M]+": (1, 1, -ELECTRON),
    "[M+C2H4O2-H]-": (-1, 1, CH3COOH - PROTON), "[M+2H]2+": (2, 1, 2 * PROTON), "[2M+NH4]+": (1, 2, NH4), "[2M+K]+": (1, 2, K),
    "[M-2H]2-": (-2, 1, -2 * PROTON), "[M+Li]+": (1, 1, LI),
    "[2M+Na-2H]-": (-1, 2, NA - 2 * PROTON), "[2M+CH2O2-H]-": (-1, 2, HCOOH - PROTON), "[2M+C2H4O2-H]-": (-1, 2, CH3COOH - PROTON),
    "[M+3H]3+": (3, 1, 3 * PROTON), "[M+2Na-H]+": (1, 1, 2 * NA - PROTON), "[2M+2Na-H]+": (1, 2, 2 * NA - PROTON),
    "[M+Ca]2+": (2, 1, CA), "[2M+Ca]2+": (2, 2, CA), "[3M+Ca]2+": (2, 3, CA), "[4M+Ca]2+": (2, 4, CA), "[5M+Ca]2+": (2, 5, CA),
    "[M+Ca-H]+": (1, 1, CA - PROTON), "[M+Br]-": (-1, 1, BR), "[M+H+Na]2+": (2, 1, PROTON + NA), "[M+H+K]2+": (2, 1, PROTON + K),
    "[M+2Na]2+": (2, 1, 2 * NA), "[M+Na-2H]-": (-1, 1, NA - 2 * PROTON), "[M+K-2H]-": (-1, 1, K - 2 * PROTON),
    "[M+C2F3O2]-": (-1, 1, TFA - PROTON), "[3M+Na]+": (1, 3, NA), "[3M+K]+": (1, 3, K), "[3M+NH4]+": (1, 3, NH4), "[3M-H]-": (-1, 3, -PROTON),
    "[M-3H2O+H]+": (1, 1, PROTON - 3 * H2O), "[M-4H2O+H]+": (1, 1, PROTON - 4 * H2O), "[2M-H2O+H]+": (1, 2, PROTON - H2O),
    "[2M-2H2O+H]+": (1, 2, PROTON - 2 * H2O), "[M-2H2O-H]-": (-1, 1, -PROTON - 2 * H2O),
    "[M]2+": (2, 1, -2 * ELECTRON), "[M]-": (-1, 1, ELECTRON), "[M-2H]-": (-1, 1, -2 * PROTON),
}
TEST_ADDUCTS = list(ADDUCTS)[:10]
INFERENCE_ADDUCTS = TEST_ADDUCTS + ["[M+C2H4O2-H]-", "[M]+"]  # candidates when a source gives no adduct label

SYNONYMS = {  # spelling (compared upper-case, spaces removed) -> canonical
    "[M+H4N]+": "[M+NH4]+", "[M+NH3+H]+": "[M+NH4]+", "[2M+H4N]+": "[2M+NH4]+", "[3M+H4N]+": "[3M+NH4]+",
    "[M+HCOO]-": "[M+CH2O2-H]-", "[M+CHO2]-": "[M+CH2O2-H]-", "[M+HCO2]-": "[M+CH2O2-H]-", "[M+FA-H]-": "[M+CH2O2-H]-", "[M+FA]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-", "[M+CH2O2]-": "[M+CH2O2-H]-", "[M+FORMATE]-": "[M+CH2O2-H]-", "[M+FORMATE-H]-": "[M+CH2O2-H]-",
    "[M+HAC-H]-": "[M+C2H4O2-H]-", "[M+CH3COO]-": "[M+C2H4O2-H]-", "[M+C2H3O2]-": "[M+C2H4O2-H]-", "[M+ACETATE]-": "[M+C2H4O2-H]-",
    "[M+CH3COOH-H]-": "[M+C2H4O2-H]-", "[M+OAC]-": "[M+C2H4O2-H]-", "[M+AC-H]-": "[M+C2H4O2-H]-", "[M+ACETATE-H]-": "[M+C2H4O2-H]-",
    "[2M+HCOO]-": "[2M+CH2O2-H]-", "[2M+FA-H]-": "[2M+CH2O2-H]-", "[2M+CH3COO]-": "[2M+C2H4O2-H]-", "[2M+HAC-H]-": "[2M+C2H4O2-H]-",
    "[M+C2HF3O2-H]-": "[M+C2F3O2]-", "[M+TFA-H]-": "[M+C2F3O2]-", "[M+CF3COO]-": "[M+C2F3O2]-", "[M+TFA]-": "[M+C2F3O2]-",
    "[M+H-H2O]+": "[M-H2O+H]+", "[M-HO]+": "[M-H2O+H]+", "[M-OH+H]+": "[M-H2O+H]+", "[M+H-2H2O]+": "[M-2H2O+H]+", "[M-H3O2]+": "[M-2H2O+H]+",
    "[M+H-3H2O]+": "[M-3H2O+H]+", "[M-H5O3]+": "[M-3H2O+H]+", "[M+H-4H2O]+": "[M-4H2O+H]+", "[M-H7O4]+": "[M-4H2O+H]+",
    "[2M-HO]+": "[2M-H2O+H]+", "[2M+H-H2O]+": "[2M-H2O+H]+", "[2M-H3O2]+": "[2M-2H2O+H]+", "[2M+H-2H2O]+": "[2M-2H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-", "[M-H3O]-": "[M-H2O-H]-", "[M-H20-H]-": "[M-H2O-H]-", "[M-H-2H2O]-": "[M-2H2O-H]-", "[M-H5O2]-": "[M-2H2O-H]-",
    "[CAT]+": "[M]+", "[CAT]2+": "[M]2+", "[M+H2]2+": "[M+2H]2+", "[M+2H]+": "[M+2H]2+", "[M+3H]+": "[M+3H]3+", "[M+H3]3+": "[M+3H]3+",
    "[M-H2]2-": "[M-2H]2-", "[M+H]": "[M+H]+", "[M-H]": "[M-H]-", "[M+NA]": "[M+Na]+", "[M+K]": "[M+K]+", "[M+NH4]": "[M+NH4]+",
    "[M+HNA]2+": "[M+H+Na]2+", "[M+H+NA]+": "[M+H+Na]2+", "[M+NA+H]2+": "[M+H+Na]2+", "[M+H+K]+": "[M+H+K]2+", "[M+K+H]2+": "[M+H+K]2+",
    "[M+NA2]2+": "[M+2Na]2+", "[M+2NA]+": "[M+2Na]2+", "[M+NA-H2]-": "[M+Na-2H]-", "[M-2H+NA]-": "[M+Na-2H]-", "[M+K-H2]-": "[M+K-2H]-",
    "[M-2H+K]-": "[M+K-2H]-", "[2M-2H+NA]-": "[2M+Na-2H]-", "[2M+NA-H2]-": "[2M+Na-2H]-", "[2M+NA2-H]+": "[2M+2Na-H]+",
    "[M+2NA-H]+": "[M+2Na-H]+", "[M-H+2NA]+": "[M+2Na-H]+",
}
_CANON_UPPER = {k.upper(): k for k in ADDUCTS}
_SYN_UPPER = {k.upper(): v for k, v in SYNONYMS.items()}
_BRACKET = re.compile(r"\[(?:\d?M|Cat)[^\[\]]*\]\d*[+-]*", re.IGNORECASE)
_BARE = re.compile(r"(\d?M(?:[+-][A-Za-z0-9]+)+)([+-]?)")
_DUAL = re.compile(r"\][+-]?\d*\s*/\s*\[")


def _lookup(s: str) -> str | None:
    s = re.sub(r"\]1([+-])$", r"]\1", s)  # [M+H]1+
    s = re.sub(r"\]\+\+$", "]2+", s)
    s = re.sub(r"\]--$", "]2-", s)
    s = re.sub(r"\]\d?([+-])\*$", r"]\1", s)  # [M]+* radical notation
    up = s.upper()
    return _CANON_UPPER.get(up) or _SYN_UPPER.get(up)


def norm_adduct(raw) -> str | None:
    """Map a raw adduct spelling onto the canonical vocabulary; None when it is not an ion of the intact molecule."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip().replace(" ", "")
    if _DUAL.search(s):
        return None
    m = _BRACKET.search(s)  # "name [M+H]+", "[M+H]+ ..."
    if m:
        return _lookup(m.group(0))
    if s in ("M+", "M+."):
        return "[M]+"
    m = _BARE.fullmatch(s)  # "M+H", "M+Cl-", "2M-2H+Na" (GNPS names, Tuebingen)
    if not m:
        return None
    body, sign = m.groups()
    for cand in ([f"[{body}]{sign}"] if sign else [f"[{body}]+", f"[{body}]-"]):
        hit = _lookup(cand)
        if hit:
            return hit
    return None


def charge(adduct: str) -> int:
    """Absolute charge of a canonical adduct."""
    return abs(ADDUCTS[adduct][0])


def polarity(adduct: str) -> str:
    """'positive' or 'negative' from the adduct's charge sign."""
    return "positive" if ADDUCTS[adduct][0] > 0 else "negative"


def precursor_mz(mass: float, adduct: str) -> float:
    """Predicted precursor m/z of a molecule of monoisotopic mass `mass` (of the structure as drawn, charges included)."""
    z, n_m, shift = ADDUCTS[adduct]
    return (n_m * mass + shift) / abs(z)


def ppm_error(observed: float, mass: float, adduct: str) -> float:
    """(observed - predicted) / predicted * 1e6."""
    pred = precursor_mz(mass, adduct)
    return (observed - pred) / pred * 1e6


def infer_adduct(mass: float, observed: float, pol: str | None, tol_ppm: float = 10.0) -> str | None:
    """The one adduct of INFERENCE_ADDUCTS whose predicted m/z lies within tol_ppm of the observed value; None when
    none or several match. `pol` restricts the sign when the source states it."""
    hits = [a for a in INFERENCE_ADDUCTS if (pol is None or polarity(a) == pol) and abs(ppm_error(observed, mass, a)) <= tol_ppm]
    return hits[0] if len(hits) == 1 else None
