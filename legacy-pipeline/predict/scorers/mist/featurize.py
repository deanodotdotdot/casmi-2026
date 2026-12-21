"""MIST's peak featurization, vendored from github.com/coleygroup/MIST at commit 48e339b (MIT, LICENSE.txt):
src/mist/utils/chem_utils.py (the element and adduct vocabularies, masses) and src/mist/data/featurizers.py
(merge_ms_spectrum, _heavy_formula_space, assign_subformulae, PeakFormula.featurize), plus the fingerprint of
src/mist/data/atlas.py (morgan4096_packed).

One spectrum under one precursor formula becomes at most MAX_PEAKS fragment tokens and a CLS token:
  1. peaks above the precursor m/z + 1 and non-positive intensities are dropped, m/z rounded to four decimals are
     merged (the first m/z kept, the larger intensity), intensities divided by their maximum and square-rooted, the 60
     most intense kept, and those at or below 0.001 dropped (upstream's merge_ms_spectrum on one spectrum);
  2. each peak is given the closest subformula of the precursor formula as the adduct's ion (every heavy-atom
     sub-vector, the hydrogen count rounded to the mass and clipped to [0, min(H, the RDBE bound)]) when the error is
     below 20 ppm of max(m/z, 200) (upstream's assign_subformulae);
  3. the ten most intense assigned peaks are the fragment tokens (formula, ion, intensity), in that order, and the
     CLS token (the precursor formula, its ion, intensity 1.0) closes the row; intensities are stored as float16, as
     the release's caches store them.

The adducts the release's checkpoints were trained on are [M+H]+ and [M+Na]+ (the MSG and CANOPUS caches and the
synthetic spectra hold only those two). How the test's other adducts are read is a choice of the scorer
(predict/scorers/mist/__init__.py, ADDUCTS); this module only implements the upstream rules for an ion of ION_LST.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from rdkit import Chem

ELECTRON_MASS = 0.00054858
VALID_ELEMENTS = ("C", "H", "As", "B", "Br", "Cl", "Co", "F", "Fe", "I", "K", "N", "Na", "O", "P", "S", "Se", "Si")
ELEMENT_INDEX = {e: i for i, e in enumerate(VALID_ELEMENTS)}
# RDKit's most common isotope masses, as upstream computes them (near-isobaric subformulae are told apart by them)
MONO_MASSES = np.array([Chem.GetPeriodicTable().GetMostCommonIsotopeMass(e) for e in VALID_ELEMENTS], np.float64)
H_MASS = float(MONO_MASSES[ELEMENT_INDEX["H"]])
ION_LST = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M+H3N+H]+", "[M]+", "[M-H4O2+H]+")
ION_INDEX = {ion: i for i, ion in enumerate(ION_LST)}
_M = dict(zip(VALID_ELEMENTS, MONO_MASSES))
ION_MASS = {
    "[M+H]+": _M["H"] - ELECTRON_MASS,
    "[M+Na]+": _M["Na"] - ELECTRON_MASS,
    "[M+K]+": _M["K"] - ELECTRON_MASS,
    "[M-H2O+H]+": -_M["O"] - _M["H"] - ELECTRON_MASS,
    "[M+H3N+H]+": _M["N"] + 4 * _M["H"] - ELECTRON_MASS,
    "[M]+": -ELECTRON_MASS,
    "[M-H4O2+H]+": -2 * _M["O"] - 3 * _M["H"] - ELECTRON_MASS,
}
RDBE_MULT = np.zeros(len(VALID_ELEMENTS), np.float64)
for _e, _w in zip(("C", "N", "P", "H", "Cl", "Br", "I", "F"), (2, 1, 1, -1, -1, -1, -1, -1)):
    RDBE_MULT[ELEMENT_INDEX[_e]] = _w
CLS_TYPE, FRAGMENT_TYPE = 3, 0
MAX_PEAKS = 10
WIDTH = MAX_PEAKS + 1
SUBFORMULA_PPM = 20.0
MAX_SPACE = 2_000_000  # heavy-atom sub-vectors enumerated per formula at most (larger formulas are refused, not truncated)
_FORMULA = re.compile(r"([A-Z][a-z]*)([0-9]*)")


def formula_vector(formula: str) -> np.ndarray | None:
    """Element counts in VALID_ELEMENTS order, or None when the formula has another element or does not parse."""
    v = np.zeros(len(VALID_ELEMENTS), np.int64)
    parts = list(_FORMULA.finditer(formula))
    if not parts or "".join(p.group(0) for p in parts) != formula:
        return None
    for p in parts:
        el, n = p.groups()
        if el not in ELEMENT_INDEX:
            return None
        v[ELEMENT_INDEX[el]] += 1 if n == "" else int(n)
    return v


def vector_formula(v) -> str:
    return "".join(e if int(v[i]) == 1 else f"{e}{int(v[i])}" for i, e in enumerate(VALID_ELEMENTS) if v[i] > 0)


def smiles_formula(smiles: str) -> str | None:
    """The neutral formula of a SMILES in VALID_ELEMENTS order (charges ignored, hydrogens counted), or None when RDKit
    cannot parse it or it holds an element outside the vocabulary."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    v = np.zeros(len(VALID_ELEMENTS), np.int64)
    for a in mol.GetAtoms():
        el = a.GetSymbol()
        if el not in ELEMENT_INDEX:
            return None
        v[ELEMENT_INDEX[el]] += 1
        v[ELEMENT_INDEX["H"]] += a.GetTotalNumHs()
    return vector_formula(v)


_MORGAN = None


def fingerprint(smiles: str) -> np.ndarray | None:
    """The 4,096-bit Morgan fingerprint (radius 2, no chirality) MIST predicts, as uint8 0/1, or None."""
    global _MORGAN
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    if _MORGAN is None:
        _MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    dense = np.zeros(4096, np.uint8)
    DataStructs.ConvertToNumpyArray(_MORGAN.GetFingerprint(mol), dense)
    return dense


def process_peaks(mzs, intensities, precursor_mz: float) -> np.ndarray:
    """(n, 2) m/z and transformed intensity, most intense first: upstream's merge_ms_spectrum on one spectrum."""
    peaks: dict[float, list[float]] = {}
    for mz, inten in zip(np.asarray(mzs, np.float64), np.asarray(intensities, np.float64)):
        if not (np.isfinite(mz) and np.isfinite(inten)):
            continue
        key = float(np.round(mz, 4))
        if key not in peaks:
            peaks[key] = [float(mz), float(inten)]
        else:
            peaks[key][1] = max(peaks[key][1], float(inten))
    merged = np.asarray(list(peaks.values()), np.float64).reshape(-1, 2)
    merged = merged[(merged[:, 0] <= precursor_mz + 1) & (merged[:, 1] > 0)]
    if len(merged) == 0:
        return merged
    merged[:, 1] = np.sqrt(merged[:, 1] / merged[:, 1].max())
    merged = merged[np.argsort(merged[:, 1])[::-1][:60]]
    return merged[merged[:, 1] > 0.001]


@lru_cache(maxsize=512)
def heavy_formula_space(formula: str):
    """Every heavy-atom sub-vector of `formula` with its mass and largest hydrogen count (upstream's
    _heavy_formula_space), or None when the space exceeds MAX_SPACE vectors."""
    root = formula_vector(formula)
    if root is None:
        return None
    root = root.astype(np.int16)
    h = ELEMENT_INDEX["H"]
    heavy_idx = np.flatnonzero(root > 0)
    heavy_idx = heavy_idx[heavy_idx != h]
    if len(heavy_idx) == 0:
        heavy = np.zeros((1, len(root)), np.int16)
    else:
        shape = tuple(int(root[i]) + 1 for i in heavy_idx)
        if int(np.prod(shape, dtype=np.float64)) > MAX_SPACE:
            return None
        counts = np.indices(shape, dtype=np.int16).reshape(len(shape), -1).T
        heavy = np.zeros((len(counts), len(root)), np.int16)
        heavy[:, heavy_idx] = counts
    masses = heavy.astype(np.float64) @ MONO_MASSES
    rdbe = 1.0 + 0.5 * (heavy.astype(np.float64) @ RDBE_MULT)
    max_h = np.minimum(np.floor(2.0 * rdbe + 1e-12).astype(np.int32), int(root[h]))
    ok = max_h >= 0
    return heavy[ok], masses[ok], max_h[ok]


def assign(peaks: np.ndarray, formula: str, ion: str, ppm: float = SUBFORMULA_PPM):
    """(formula vectors (k, 18), intensities (k,), the explained share) of the peaks given a subformula of `formula`
    as `ion` within `ppm` (upstream's assign_subformulae, vectorised over the peaks), in the peaks' order; the explained
    share is the assigned peaks' transformed intensity over all of `peaks`'. None when the formula space is refused."""
    space = heavy_formula_space(formula)
    if space is None:
        return None
    heavy, heavy_masses, max_h = space
    if len(peaks) == 0:
        return np.zeros((0, len(VALID_ELEMENTS)), np.int16), np.zeros(0), 0.0
    ion_mass = ION_MASS[ion]
    mz = peaks[:, 0]
    out_v, out_i = [], []
    for j in range(len(mz)):  # one peak at a time keeps the memory at the size of the space
        hc = np.clip(np.floor((mz[j] - ion_mass - heavy_masses) / H_MASS + 0.5).astype(np.int32), 0, max_h)
        err = np.abs(mz[j] - (heavy_masses + hc * H_MASS + ion_mass))
        best = int(np.argmin(err))
        if float(err[best]) / max(float(mz[j]), 200.0) * 1e6 >= ppm:
            continue
        v = heavy[best].copy()
        v[ELEMENT_INDEX["H"]] = hc[best]
        out_v.append(v)
        out_i.append(peaks[j, 1])
    total = float(peaks[:, 1].sum())
    explained = float(np.sum(out_i)) / total if total > 0 else 0.0
    if not out_v:
        return np.zeros((0, len(VALID_ELEMENTS)), np.int16), np.zeros(0), explained
    return np.asarray(out_v, np.int16), np.asarray(out_i, np.float64), explained


def tokens(peaks: np.ndarray, formula: str, assign_ion: str, token_ion: str | None = None):
    """One spectrum's model row under `formula`: (form_vec (WIDTH, 18) float32, ion_vec (WIDTH,), intens (WIDTH,)
    float32, types (WIDTH,), length, explained share), zero-padded to WIDTH; or None when the formula is refused.
    The peaks are assigned as `assign_ion`; every token (fragments and CLS) carries `token_ion` (default `assign_ion`,
    upstream's case)."""
    a = assign(peaks, formula, assign_ion)
    if a is None:
        return None
    vecs, inten, explained = a
    ion_index = ION_INDEX[token_ion or assign_ion]
    order = np.argsort(inten)[::-1][:MAX_PEAKS]  # upstream's order: np.argsort(...)[::-1][:max_peaks]
    n = len(order)
    form = np.zeros((WIDTH, len(VALID_ELEMENTS)), np.float32)
    ions = np.zeros(WIDTH, np.int64)
    ints = np.zeros(WIDTH, np.float32)
    types = np.zeros(WIDTH, np.int64)
    form[:n] = vecs[order]
    ions[: n + 1] = ion_index
    ints[:n] = inten[order].astype(np.float16).astype(np.float32)
    types[:n] = FRAGMENT_TYPE
    form[n] = formula_vector(formula)
    ints[n] = 1.0
    types[n] = CLS_TYPE
    return form, ions, ints, types, n + 1, explained
