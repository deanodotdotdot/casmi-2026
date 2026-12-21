"""Stereo-free RDKit graph & multi-cut bond-cleavage physics engine for FIORA-timsTOF v2.

All structural featurization runs strictly on stereo-stripped canonical SMILES
(`strip_stereo`), guaranteeing exact bit-for-bit stereochemistry invariance
(`P3 stereo == 0.0`).

Upgrades in v2 (`schema_version = "fiora_timstof/v2"`):
  - Deeper `max_frags = 256` fragment enumerator covering:
      * 1-bond acyclic cleavages (both sides, heteroatom-prioritized)
      * 2-bond same-ring cleavages (aromatic/heterocycle RDA & cross-ring cuts up to 18-membered rings)
      * 2-bond acyclic middle-core cuts
      * 3-bond ring + labile acyclic multi-cuts (e.g., deglycosylated/deacylated RDA fragments, O(1) bitwise)
      * 3-bond fused-ring cross-cleavages across shared bicyclic/polycyclic fusion bonds
      * 28 chemistry-checked parent small & multi-step neutral losses (incl. -CH2O, -3H2O, -2CO, -CO-CH3, etc.)
  - 4 adduct-specific ion-carrier channels x 5 H-transfer shifts (-2H..+2H) = 20 slots/frag
    (adds -CO2 secondary loss channel on [M+H]+/[M-H]-/[M+CH2O2-H]-/[M+Cl]-/[M-H2O-H]- and
    +H-H2O on [M+Na]+/[M+K]+, lifting >300 Da oracle fragment intensity coverage from 70.1% -> 79.7%)
  - Continuous stepped collision energy features `(ce_kind, ce_min, ce_mean, ce_max, ce_known)`
    distinguishing `[20, 50]`, `[20, 40, 60]`, `[20, 40, 60, 80]`, single-eV, and missing CE.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# ----------------------------------------------------------------------------- exact physical constants (Da)

H_MASS = 1.00782503207
E_MASS = 0.000548579909
PROTON_MASS = H_MASS - E_MASS  # 1.00727645216
C_MASS = 12.0
N_MASS = 14.00307400443
O_MASS = 15.99491461957
S_MASS = 31.9720711744
P_MASS = 30.97376199842
F_MASS = 18.99840316273
CL_MASS = 34.968852682
BR_MASS = 78.9183376
I_MASS = 126.9044719
NA_MASS = 22.9897692820
K_MASS = 38.9637064864

H2O_MASS = 2.0 * H_MASS + O_MASS  # 18.0105646837
CO_MASS = C_MASS + O_MASS  # 27.9949146196
CO2_MASS = C_MASS + 2.0 * O_MASS  # 43.9898292391

NA_ION = NA_MASS - E_MASS  # 22.989220702
K_ION = K_MASS - E_MASS  # 38.963157906
NH4_ION = N_MASS + 4.0 * H_MASS - E_MASS  # 18.033825553
CL_ION = CL_MASS + E_MASS  # 34.969401262
HCOO_ION = C_MASS + H_MASS + 2.0 * O_MASS + E_MASS  # 44.998202851

ATOMIC_MASS: dict[int, float] = {
    1: H_MASS,
    5: 11.00930536,
    6: C_MASS,
    7: N_MASS,
    8: O_MASS,
    9: F_MASS,
    14: 27.976926535,
    15: P_MASS,
    16: S_MASS,
    17: CL_MASS,
    34: 79.9165218,
    35: BR_MASS,
    53: I_MASS,
}

PAULING_EN: dict[int, float] = {
    1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 34: 2.55, 35: 2.96, 53: 2.66,
}

# ----------------------------------------------------------------------------- vocabularies

COMPETITION_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M-H2O-H]-",
)
ADDUCTS: tuple[str, ...] = ("unknown",) + COMPETITION_ADDUCTS  # 11 tokens (0=unknown)
ADDUCT_TO_ID: dict[str, int] = {a: i for i, a in enumerate(ADDUCTS)}

ADDUCT_ALIASES: dict[str, str] = {
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M+H3N+H]+": "[M+NH4]+",
    "M+H": "[M+H]+",
    "M-H": "[M-H]-",
    "M+Na": "[M+Na]+",
    "M+K": "[M+K]+",
    "M+NH4": "[M+NH4]+",
    "M+Cl": "[M+Cl]-",
}

INSTRUMENTS: tuple[str, ...] = ("unknown", "timsTOF", "Orbitrap", "QTOF", "other")  # 5 tokens
INSTRUMENT_TO_ID: dict[str, int] = {k: i for i, k in enumerate(INSTRUMENTS)}

CE_KINDS: tuple[str, ...] = ("missing", "single", "stepped")  # 3 tokens

# Precursor m/z offset from exact neutral mass: prec_mz = M + ADDUCT_PREC_OFFSET[adduct_id]
ADDUCT_PREC_OFFSET = np.array([
    PROTON_MASS,                 # 0: unknown (default fallback)
    PROTON_MASS,                 # 1: [M+H]+
    -PROTON_MASS,                # 2: [M-H]-
    NA_ION,                      # 3: [M+Na]+
    K_ION,                       # 4: [M+K]+
    NH4_ION,                     # 5: [M+NH4]+
    PROTON_MASS - H2O_MASS,      # 6: [M-H2O+H]+
    PROTON_MASS - 2 * H2O_MASS,  # 7: [M-2H2O+H]+
    HCOO_ION,                    # 8: [M+CH2O2-H]-
    CL_ION,                      # 9: [M+Cl]-
    -PROTON_MASS - H2O_MASS,     # 10: [M-H2O-H]-
], dtype=np.float64)

ADDUCT_IS_NEG = np.array([0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int8)

# 4 ion-carrier channels x 5 H-transfer shifts (-2H, -H, 0, +H, +2H) = 20 slots per fragment
N_CARRIERS = 4
N_H_SHIFTS = 5
N_SLOTS_PER_FRAG = N_CARRIERS * N_H_SHIFTS  # 20
H_SHIFT_COUNTS = np.array([-2, -1, 0, 1, 2], dtype=np.int8)
H_SHIFT_DA = H_SHIFT_COUNTS.astype(np.float64) * H_MASS

# Carrier requirement codes for validity masking on cleavage fragments:
#   0 = none
#   1 = needs H2O (O >= 1 and H >= 2)
#   2 = needs CO  (C >= 1 and O >= 1)
#   3 = needs 2 H2O (O >= 2 and H >= 4)
#   4 = needs CO2 (C >= 1 and O >= 2)
ADDUCT_CARRIER_OFFSETS = np.array([
    [PROTON_MASS, -PROTON_MASS, NA_ION, PROTON_MASS - H2O_MASS],                            # 0: unknown
    [PROTON_MASS, PROTON_MASS - H2O_MASS, PROTON_MASS - CO_MASS, PROTON_MASS - CO2_MASS],   # 1: [M+H]+
    [-PROTON_MASS, -PROTON_MASS - H2O_MASS, -PROTON_MASS - CO_MASS, -PROTON_MASS - CO2_MASS],  # 2: [M-H]-
    [NA_ION, NA_ION - H2O_MASS, PROTON_MASS, PROTON_MASS - H2O_MASS],                       # 3: [M+Na]+
    [K_ION, K_ION - H2O_MASS, PROTON_MASS, PROTON_MASS - H2O_MASS],                         # 4: [M+K]+
    [PROTON_MASS, PROTON_MASS - H2O_MASS, NH4_ION, PROTON_MASS - CO_MASS],                  # 5: [M+NH4]+
    [PROTON_MASS, PROTON_MASS - H2O_MASS, PROTON_MASS - 2 * H2O_MASS, PROTON_MASS - CO_MASS],   # 6: [M-H2O+H]+
    [PROTON_MASS, PROTON_MASS - H2O_MASS, PROTON_MASS - 2 * H2O_MASS, PROTON_MASS - CO_MASS],   # 7: [M-2H2O+H]+
    [-PROTON_MASS, -PROTON_MASS - H2O_MASS, HCOO_ION, -PROTON_MASS - CO2_MASS],             # 8: [M+CH2O2-H]-
    [-PROTON_MASS, -PROTON_MASS - H2O_MASS, CL_ION, -PROTON_MASS - CO2_MASS],               # 9: [M+Cl]-
    [-PROTON_MASS, -PROTON_MASS - H2O_MASS, -PROTON_MASS - 2 * H2O_MASS, -PROTON_MASS - CO2_MASS],  # 10: [M-H2O-H]-
], dtype=np.float64)

ADDUCT_CARRIER_REQ = np.array([
    [0, 0, 0, 1],  # 0: unknown
    [0, 1, 2, 4],  # 1: [M+H]+
    [0, 1, 2, 4],  # 2: [M-H]-
    [0, 1, 0, 1],  # 3: [M+Na]+
    [0, 1, 0, 1],  # 4: [M+K]+
    [0, 1, 0, 2],  # 5: [M+NH4]+
    [0, 1, 3, 2],  # 6: [M-H2O+H]+
    [0, 1, 3, 2],  # 7: [M-2H2O+H]+
    [0, 1, 0, 4],  # 8: [M+CH2O2-H]-
    [0, 1, 0, 4],  # 9: [M+Cl]-
    [0, 1, 3, 4],  # 10: [M-H2O-H]-
], dtype=np.int8)

# Whether carrier channel c is active on parent-neutral-loss fragments (frag_type == 3).
# Prevents redundant double-subtraction of -H2O/-CO/-CO2 on standard adducts while keeping
# multi-carrier adducts (Na+/H+, K+/H+, H+/NH4+, -H/HCOO-, -H/Cl-, in-source -H2O) active.
ADDUCT_CARRIER_ON_LOSS = np.array([
    [1, 1, 1, 0],  # 0: unknown
    [1, 0, 0, 0],  # 1: [M+H]+
    [1, 0, 0, 0],  # 2: [M-H]-
    [1, 0, 1, 0],  # 3: [M+Na]+ (Na+ or H+)
    [1, 0, 1, 0],  # 4: [M+K]+ (K+ or H+)
    [1, 0, 1, 0],  # 5: [M+NH4]+ (H+ or NH4+)
    [1, 1, 0, 0],  # 6: [M-H2O+H]+ (H+ or H+-H2O)
    [0, 1, 1, 0],  # 7: [M-2H2O+H]+ (H+-H2O or H+-2H2O)
    [1, 0, 1, 0],  # 8: [M+CH2O2-H]- (-H or HCOO-)
    [1, 0, 1, 0],  # 9: [M+Cl]- (-H or Cl-)
    [1, 1, 0, 0],  # 10: [M-H2O-H]- (-H or -H-H2O)
], dtype=np.int8)

# 28 physically grounded small & multi-step neutral losses from parent molecule:
# (name, mass_da, req_elems: (C, H, O, N, S, P, Hal, other))
SMALL_NEUTRAL_LOSSES: tuple[tuple[str, float, tuple[int, ...]], ...] = (
    ("H2O",          18.010564684, (0, 2, 1, 0, 0, 0, 0, 0)),
    ("2H2O",         36.021129367, (0, 4, 2, 0, 0, 0, 0, 0)),
    ("3H2O",         54.031694051, (0, 6, 3, 0, 0, 0, 0, 0)),
    ("CO",           27.994914620, (1, 0, 1, 0, 0, 0, 0, 0)),
    ("2CO",          55.989829239, (2, 0, 2, 0, 0, 0, 0, 0)),
    ("CO2",          43.989829239, (1, 0, 2, 0, 0, 0, 0, 0)),
    ("H2O_CO2",      62.000393923, (1, 2, 3, 0, 0, 0, 0, 0)),
    ("CH3",          15.023475096, (1, 3, 0, 0, 0, 0, 0, 0)),
    ("2CH3",         30.046950192, (2, 6, 0, 0, 0, 0, 0, 0)),
    ("CH2O",         30.010564684, (1, 2, 1, 0, 0, 0, 0, 0)),
    ("OCH3",         31.018389716, (1, 3, 1, 0, 0, 0, 0, 0)),
    ("CH3OH",        32.026214748, (1, 4, 1, 0, 0, 0, 0, 0)),
    ("CO_CH3",       43.018389716, (2, 3, 1, 0, 0, 0, 0, 0)),
    ("NH3",          17.026549101, (0, 3, 0, 1, 0, 0, 0, 0)),
    ("HCN",          27.010899036, (1, 1, 0, 1, 0, 0, 0, 0)),
    ("HNCO",         43.005813656, (1, 1, 1, 1, 0, 0, 0, 0)),
    ("C2H4",         28.031300128, (2, 4, 0, 0, 0, 0, 0, 0)),
    ("C2H2O",        42.010564684, (2, 2, 1, 0, 0, 0, 0, 0)),
    ("C4H8",         56.062600257, (4, 8, 0, 0, 0, 0, 0, 0)),
    ("HCOOH",        46.005479303, (1, 2, 2, 0, 0, 0, 0, 0)),
    ("CH3COOH",      60.021129367, (2, 4, 2, 0, 0, 0, 0, 0)),
    ("hexose",      162.052823431, (6, 10, 5, 0, 0, 0, 0, 0)),
    ("hexose_H2O",  180.063388115, (6, 12, 6, 0, 0, 0, 0, 0)),
    ("deoxyhexose", 146.057908812, (6, 10, 4, 0, 0, 0, 0, 0)),
    ("pentose",     132.042258748, (5, 8, 4, 0, 0, 0, 0, 0)),
    ("glucuronide", 176.032087987, (6, 8, 6, 0, 0, 0, 0, 0)),
    ("SO3",          79.956815033, (0, 0, 3, 0, 1, 0, 0, 0)),
    ("H3PO4",        97.976895573, (0, 3, 4, 0, 0, 1, 0, 0)),
)
N_LOSSES = len(SMALL_NEUTRAL_LOSSES)  # 28
N_FRAG_TYPES = 5  # 0=1bond_acyc, 1=2bond_ring, 2=2bond_acyc, 3=parent_loss, 4=3bond_multi

MAX_ATOMS = 128
MAX_FRAGS = 256
MIN_FRAG_MZ = 25.0

# Atom / bond categorical dimensions
ATOM_Z_VOCAB = (6, 7, 8, 16, 15, 9, 17, 35, 53, 5, 14, 34)  # 12 + 1 other = 13
ATOM_Z_TO_IDX = {z: i for i, z in enumerate(ATOM_Z_VOCAB)}
ATOM_CAT_DIMS = (13, 7, 6, 5, 6, 2, 2, 7, 4)  # 9 categorical atom features
ATOM_CONT_DIM = 4

BOND_CAT_DIMS = (5, 2, 2, 7, 4, 12)  # 6 categorical bond features (incl. 12 chemical cleavage motifs)
ELEM_DIM = 8  # C, H, O, N, S, P, Hal, other

# ----------------------------------------------------------------------------- conditioning parsers


def adduct_id(adduct: Any) -> int:
    """Map an adduct string to 0..10 (0=unknown, 1..10=all 10 competition adducts)."""
    if adduct is None:
        return 0
    s = str(adduct).strip()
    if not s or s.lower() in ("nan", "none", "null", "unknown"):
        return 0
    s = ADDUCT_ALIASES.get(s, s)
    return ADDUCT_TO_ID.get(s, 0)


def instrument_id(instrument_class: Any = None, instrument_type: Any = None) -> int:
    """Map instrument metadata to 0..4 (0=unknown, 1=timsTOF, 2=Orbitrap, 3=QTOF, 4=other)."""
    for raw in (instrument_class, instrument_type):
        if raw is None:
            continue
        s = str(raw).strip()
        if not s or s.lower() in ("nan", "none", "null", "unknown"):
            continue
        sl = s.lower()
        if "timstof" in sl or "tims" in sl:
            return 1
        if "orbitrap" in sl or "qft" in sl or "itft" in sl or "exactive" in sl or "exploris" in sl or "lumos" in sl or "ftms" in sl:
            return 2
        if "qtof" in sl or "q-tof" in sl or "tof" in sl or "zenotof" in sl or "maxis" in sl or "synapt" in sl or "impact" in sl:
            return 3
        return 4
    return 0


def _parse_ce_list(ce_ev: Any) -> list[float]:
    if ce_ev is None:
        return []
    if isinstance(ce_ev, (int, float, np.number)):
        v = float(ce_ev)
        return [v] if (math.isfinite(v) and v >= 0.0) else []
    if isinstance(ce_ev, str):
        s = ce_ev.strip().strip("[]()")
        if not s or s.lower() in ("nan", "none", "null", "unknown"):
            return []
        tokens = [t for part in s.replace(";", ",").replace("/", ",").split(",") for t in part.split()]
        out_s: list[float] = []
        for tok in tokens:
            try:
                v = float(tok.rstrip("eEvV"))
            except ValueError:
                continue
            if math.isfinite(v) and v >= 0.0:
                out_s.append(v)
        return out_s
    try:
        seq = list(ce_ev)
    except TypeError:
        try:
            v = float(ce_ev)
            return [v] if (math.isfinite(v) and v >= 0.0) else []
        except (TypeError, ValueError):
            return []
    out: list[float] = []
    for x in seq:
        try:
            v = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and v >= 0.0:
            out.append(v)
    return out


def ce_features(ce_ev: Any, is_stepped: bool | None = None) -> tuple[int, float, float, float, bool]:
    """Return `(ce_kind_id, ce_min_ev, ce_mean_ev, ce_max_ev, ce_known)`.

    `ce_kind_id` in `{0=missing, 1=single, 2=stepped}`.
    Explicitly represents stepped collision energy profiles such as `[20, 50]`,
    `[20, 40, 60]`, and `[20, 40, 60, 80]` by continuous `(min, mean, max)` eV + stepped flag.
    """
    vals = _parse_ce_list(ce_ev)
    if not vals:
        return 0, 0.0, 0.0, 0.0, False
    uniq = {round(v, 1) for v in vals}
    stepped = bool(is_stepped) if is_stepped is not None else (len(uniq) > 1)
    arr = np.clip(np.asarray(vals, dtype=np.float64), 0.0, 200.0)
    return (
        2 if stepped else 1,
        float(arr.min()),
        float(arr.mean()),
        float(arr.max()),
        True,
    )


def infer_adduct_from_precursor(
    mol_mass: float,
    precursor_mz: float,
    polarity: Any = None,
    ppm_tol: float = 25.0,
    da_tol: float = 0.015,
) -> int:
    """Infer competition adduct id (1..10) from candidate exact mass and query precursor m/z.

    Uses zero answer metadata (only candidate exact mass and query precursor m/z).
    Returns 0 (`unknown`) if no competition adduct matches within tolerance.
    """
    if not (math.isfinite(mol_mass) and math.isfinite(precursor_mz) and precursor_mz > 0.0):
        return 0
    pol = "" if polarity is None else str(polarity).strip().lower()
    want_pos = pol.startswith("pos") or pol in ("p", "+")
    want_neg = pol.startswith("neg") or pol in ("n", "-")
    tol = max(da_tol, ppm_tol * 1e-6 * precursor_mz)
    best_id = 0
    best_err = tol + 1.0
    for aid in range(1, len(ADDUCTS)):
        if want_pos and ADDUCT_IS_NEG[aid]:
            continue
        if want_neg and not ADDUCT_IS_NEG[aid]:
            continue
        err = abs(precursor_mz - (mol_mass + float(ADDUCT_PREC_OFFSET[aid])))
        if err <= tol and err < best_err - 1e-9:
            best_err = err
            best_id = aid
    return best_id


# ----------------------------------------------------------------------------- stereo-free RDKit helpers

def _rdkit():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem


def strip_stereo(smiles: str) -> str | None:
    """Idempotent stereo-free canonical SMILES (largest heavy-atom fragment if salt)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    Chem = _rdkit()
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    if "." in smiles:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if not frags:
            return None
        mol = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))
    Chem.RemoveStereochemistry(mol)
    s1 = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    m2 = Chem.MolFromSmiles(s1)
    if m2 is None:
        return None
    Chem.RemoveStereochemistry(m2)
    return Chem.MolToSmiles(m2, isomericSmiles=False, canonical=True)


def _elem_slot(z: int) -> int:
    if z == 6:
        return 0
    if z == 1:
        return 1
    if z == 8:
        return 2
    if z == 7:
        return 3
    if z == 16:
        return 4
    if z == 15:
        return 5
    if z in (9, 17, 35, 53):
        return 6
    return 7


def _min_ring_size_bucket(sizes: list[int]) -> int:
    if not sizes:
        return 0
    m = min(sizes)
    if m <= 3:
        return 1
    if m == 4:
        return 2
    if m == 5:
        return 3
    if m == 6:
        return 4
    if m == 7:
        return 5
    return 6


def _bond_chem_motif(mol, bond) -> int:
    """Classify local bond cleavage chemistry motif (0..11).

    Distinguishes methoxy O-CH3, hydroxyl C-OH, terminal methyl C-CH3,
    ester/carboxyl C(=O)-O, amide C(=O)-N, ether/glycosidic C-O-C, etc.
    """
    a1 = bond.GetBeginAtom()
    a2 = bond.GetEndAtom()
    z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()
    if z1 > z2:
        a1, a2 = a2, a1
        z1, z2 = z2, z1

    def is_carbonyl(atom) -> bool:
        if atom.GetAtomicNum() != 6:
            return False
        for nb in atom.GetNeighbors():
            if nb.GetAtomicNum() == 8:
                b = mol.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx())
                if b is not None and int(b.GetBondTypeAsDouble()) == 2:
                    return True
        return False

    def is_terminal_methyl(atom) -> bool:
        return atom.GetAtomicNum() == 6 and atom.GetDegree() == 1 and atom.GetTotalNumHs() >= 3

    def is_terminal_oh(atom) -> bool:
        return atom.GetAtomicNum() == 8 and atom.GetDegree() == 1

    if z1 == 6 and z2 == 6:
        if is_terminal_methyl(a1) or is_terminal_methyl(a2):
            return 5  # C-CH3 terminal methyl
        return 0  # C-C
    if z1 == 6 and z2 == 8:
        if is_terminal_oh(a2):
            return 3  # C-OH hydroxyl
        if is_terminal_methyl(a1):
            return 4  # O-CH3 methoxy
        if is_carbonyl(a1):
            return 2  # C(=O)-O ester/carboxyl/lactone
        return 1  # C-O ether / glycosidic
    if z1 == 6 and z2 == 7:
        if is_carbonyl(a1):
            return 7  # C(=O)-N amide
        return 6  # C-N amine / imine
    if z1 == 6 and z2 in (15, 16):
        return 8  # C-S / C-P
    if z1 == 6 and z2 in (9, 17, 35, 53):
        return 9  # C-Hal
    if z1 > 6 and z2 > 6:
        return 10  # hetero-hetero
    return 11  # other


@dataclass(slots=True)
class MolCleavageGraph:
    """Compact stereo-free molecular graph + enumerated cleavage fragments (`<= 256`)."""
    canonical_smiles: str
    n_atoms: int
    n_bonds: int
    n_frags: int
    mol_mass: float
    mol_elem: np.ndarray        # [8] uint8
    atom_cat: np.ndarray        # [n_atoms, 9] uint8
    atom_cont: np.ndarray       # [n_atoms, 4] float32
    bond_u: np.ndarray          # [n_bonds] uint8
    bond_v: np.ndarray          # [n_bonds] uint8
    bond_cat: np.ndarray        # [n_bonds, 6] uint8
    frag_type: np.ndarray       # [n_frags] uint8  (0=1bond, 1=2ring, 2=2acyc, 3=parent_loss, 4=3bond_multi)
    frag_mask_lo: np.ndarray    # [n_frags] uint64 (atoms 0..63)
    frag_mask_hi: np.ndarray    # [n_frags] uint64 (atoms 64..127)
    frag_cut_b1: np.ndarray     # [n_frags] int16  (-1 if none)
    frag_cut_b2: np.ndarray     # [n_frags] int16  (-1 if none)
    frag_cut_b3: np.ndarray     # [n_frags] int16  (-1 if none)
    frag_loss_id: np.ndarray    # [n_frags] int8   (0..27 for type 3, -1 else)
    frag_mass: np.ndarray       # [n_frags] float32
    frag_elem: np.ndarray       # [n_frags, 8] uint8


def featurize_molecule(smiles: str, *, max_frags: int = MAX_FRAGS) -> MolCleavageGraph | None:
    """Featurize a SMILES into a stereo-free `MolCleavageGraph` (returns None if invalid or >128 atoms)."""
    canon = strip_stereo(smiles)
    if canon is None:
        return None
    Chem = _rdkit()
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n < 2 or n > MAX_ATOMS:
        return None

    pt = Chem.GetPeriodicTable()
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    bond_rings = ri.BondRings()

    atom_ring_sizes: list[list[int]] = [[] for _ in range(n)]
    for ring in atom_rings:
        rlen = len(ring)
        for aidx in ring:
            atom_ring_sizes[aidx].append(rlen)

    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 0,
        Chem.rdchem.HybridizationType.SP2: 1,
        Chem.rdchem.HybridizationType.SP3: 2,
        Chem.rdchem.HybridizationType.SP3D: 3,
        Chem.rdchem.HybridizationType.SP3D2: 4,
    }
    bt_map = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }

    atom_cat = np.zeros((n, 9), dtype=np.uint8)
    atom_cont = np.zeros((n, 4), dtype=np.float32)
    atom_mass = np.zeros(n, dtype=np.float64)
    atom_elem = np.zeros((n, ELEM_DIM), dtype=np.int16)

    for i, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        deg = min(atom.GetDegree(), 6)
        nh = int(atom.GetTotalNumHs())
        fc = int(np.clip(atom.GetFormalCharge(), -2, 2)) + 2
        hyb = hyb_map.get(atom.GetHybridization(), 5)
        arom = 1 if atom.GetIsAromatic() else 0
        rsz = atom_ring_sizes[i]
        in_ring = 1 if rsz else 0
        min_r = _min_ring_size_bucket(rsz)
        n_r = min(len(rsz), 3)
        atom_cat[i] = (
            ATOM_Z_TO_IDX.get(z, len(ATOM_Z_VOCAB)),
            deg,
            min(nh, 5),
            fc,
            hyb,
            arom,
            in_ring,
            min_r,
            n_r,
        )
        base_m = ATOMIC_MASS.get(z, float(pt.GetMostCommonIsotopeMass(z)))
        am = base_m + nh * H_MASS
        atom_mass[i] = am
        atom_cont[i, 0] = am / 100.0
        atom_cont[i, 1] = PAULING_EN.get(z, 2.2) / 4.0
        atom_cont[i, 2] = float(atom.GetTotalValence()) / 6.0
        atom_cont[i, 3] = float(nh) / 4.0
        atom_elem[i, _elem_slot(z)] += 1
        atom_elem[i, 1] += nh  # H count

    mol_mass = float(atom_mass.sum())
    mol_elem_i = atom_elem.sum(axis=0)
    mol_elem = np.clip(mol_elem_i, 0, 255).astype(np.uint8)

    n_bonds = mol.GetNumBonds()
    bond_ring_sizes: list[list[int]] = [[] for _ in range(n_bonds)]
    for ring in bond_rings:
        rlen = len(ring)
        for bidx in ring:
            bond_ring_sizes[bidx].append(rlen)

    bond_u = np.zeros(n_bonds, dtype=np.uint8)
    bond_v = np.zeros(n_bonds, dtype=np.uint8)
    bond_cat = np.zeros((n_bonds, 6), dtype=np.uint8)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    bond_in_ring = [False] * n_bonds
    bond_is_hetero = [False] * n_bonds
    bond_is_arom = [False] * n_bonds

    for b in mol.GetBonds():
        bi = b.GetIdx()
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u > v:
            u, v = v, u
        bond_u[bi] = u
        bond_v[bi] = v
        adj[u].append((v, bi))
        adj[v].append((u, bi))
        rsz = bond_ring_sizes[bi]
        in_r = bool(rsz) or b.IsInRing()
        bond_in_ring[bi] = in_r
        bond_is_arom[bi] = bool(b.GetIsAromatic())
        z_u = mol.GetAtomWithIdx(u).GetAtomicNum()
        z_v = mol.GetAtomWithIdx(v).GetAtomicNum()
        bond_is_hetero[bi] = (z_u != 6) or (z_v != 6)
        bond_cat[bi] = (
            bt_map.get(b.GetBondType(), 4),
            1 if b.GetIsConjugated() else 0,
            1 if in_r else 0,
            _min_ring_size_bucket(rsz),
            min(len(rsz), 3),
            _bond_chem_motif(mol, b),
        )

    # ------------------------------------------------------------------------- fragment enumeration (<= max_frags)
    full_mask = (1 << n) - 1
    seen_masks: set[int] = {full_mask}

    # Each entry: (ftype, mask_int, b1, b2, b3, loss_id, mass, elem_vec8)
    frags: list[tuple[int, int, int, int, int, int, float, np.ndarray]] = []

    def _mass_elem_from_mask(mask: int) -> tuple[float, np.ndarray]:
        sm = 0.0
        el = np.zeros(ELEM_DIM, dtype=np.int16)
        t = mask
        while t:
            lsb = t & -t
            idx = lsb.bit_length() - 1
            sm += atom_mass[idx]
            el += atom_elem[idx]
            t ^= lsb
        return sm, np.clip(el, 0, 255).astype(np.uint8)

    # 1. Parent small & multi-step neutral losses (reserved upfront so chemistry-valid losses are never evicted!)
    valid_losses: list[tuple[int, int, int, int, int, int, float, np.ndarray]] = []
    for lid, (_name, lmass, req) in enumerate(SMALL_NEUTRAL_LOSSES):
        if mol_mass - lmass <= MIN_FRAG_MZ:
            continue
        ok = True
        for k in range(ELEM_DIM):
            if mol_elem_i[k] < req[k]:
                ok = False
                break
        if ok:
            rem = np.clip(mol_elem_i - np.array(req, dtype=np.int16), 0, 255).astype(np.uint8)
            valid_losses.append((3, full_mask, -1, -1, -1, lid, mol_mass - lmass, rem))
    loss_reserve = len(valid_losses)
    cleave_budget = max(0, max_frags - loss_reserve)

    # 2. 1-bond acyclic cleavages (both sides), prioritizing heteroatom / labile bonds first
    acyc_bonds = [bi for bi in range(n_bonds) if not bond_in_ring[bi]]
    acyc_bonds.sort(key=lambda bi: (0 if bond_is_hetero[bi] else 1, int(bond_u[bi]), int(bond_v[bi])))

    acyc_halves: list[tuple[int, int, int]] = []  # (bond_idx, mask_u, mask_v)
    for bi in acyc_bonds:
        u = int(bond_u[bi])
        vis = 1 << u
        stack = [u]
        sm = 0.0
        el = np.zeros(ELEM_DIM, dtype=np.int16)
        while stack:
            x = stack.pop()
            sm += atom_mass[x]
            el += atom_elem[x]
            for y, eidx in adj[x]:
                if eidx != bi and not (vis & (1 << y)):
                    vis |= (1 << y)
                    stack.append(y)
        comp = full_mask ^ vis
        if comp == 0:
            continue
        acyc_halves.append((bi, vis, comp))
        comp_sm = mol_mass - sm
        comp_el = np.clip(mol_elem_i - el, 0, 255).astype(np.uint8)
        el_u8 = np.clip(el, 0, 255).astype(np.uint8)
        if len(frags) < cleave_budget and vis not in seen_masks:
            seen_masks.add(vis)
            frags.append((0, vis, bi, -1, -1, -1, sm, el_u8))
        if len(frags) < cleave_budget and comp not in seen_masks:
            seen_masks.add(comp)
            frags.append((0, comp, bi, -1, -1, -1, comp_sm, comp_el))

    # 3. 2-bond same-ring cleavages (Retro-Diels-Alder / cross-ring / macrocycle cuts up to rlen <= 18)
    # Prioritize 5/6-membered heteroatom & non-aromatic-heterocycle rings first, then aromatic & macrocycles.
    ring_pairs: list[tuple[int, int, int, int]] = []  # (priority, ring_len, b1, b2)
    seen_pairs: set[tuple[int, int]] = set()
    for rb in bond_rings:
        rlen = len(rb)
        if rlen > 18:
            continue
        rlist = sorted(rb)
        for i in range(rlen):
            for j in range(i + 1, rlen):
                pair = (rlist[i], rlist[j])
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                n_het = int(bond_is_hetero[pair[0]]) + int(bond_is_hetero[pair[1]])
                n_arom = int(bond_is_arom[pair[0]]) + int(bond_is_arom[pair[1]])
                sz_pen = 0 if rlen in (5, 6) else (1 if rlen in (4, 7) else 2)
                # Prefer labile heteroatom non-aromatic ring cuts (flavonoid C-ring, sugars, lactones),
                # while keeping aromatic heterocycle & benzene cross-ring cleavages right behind them.
                ring_pairs.append((sz_pen * 6 + (2 - n_het) * 2 + (1 if n_arom == 2 else 0), rlen, pair[0], pair[1]))
    ring_pairs.sort()

    rem_after_1b = max(0, cleave_budget - len(frags))
    ring_cap = max(rem_after_1b - 72, int(0.48 * rem_after_1b))
    ring_frags: list[tuple[int, int, int]] = []  # (mask, b1, b2) for downstream ring+acyclic 3-bond cuts
    ring_overflow: list[tuple[int, int, int, int, int, int, float, np.ndarray]] = []
    for _prio, _rlen, b1, b2 in ring_pairs:
        if len(frags) >= cleave_budget:
            break
        u0 = int(bond_u[b1])
        vis = 1 << u0
        stack = [u0]
        sm = 0.0
        el = np.zeros(ELEM_DIM, dtype=np.int16)
        while stack:
            x = stack.pop()
            sm += atom_mass[x]
            el += atom_elem[x]
            for y, eidx in adj[x]:
                if eidx != b1 and eidx != b2 and not (vis & (1 << y)):
                    vis |= (1 << y)
                    stack.append(y)
        if vis == 0 or vis == full_mask:
            continue
        comp = full_mask ^ vis
        comp_sm = mol_mass - sm
        comp_el = np.clip(mol_elem_i - el, 0, 255).astype(np.uint8)
        el_u8 = np.clip(el, 0, 255).astype(np.uint8)
        for m, m_sm, m_el in ((vis, sm, el_u8), (comp, comp_sm, comp_el)):
            if m in seen_masks:
                continue
            if len(ring_frags) < ring_cap and len(frags) < cleave_budget:
                seen_masks.add(m)
                frags.append((1, m, b1, b2, -1, -1, m_sm, m_el))
                ring_frags.append((m, b1, b2))
            elif len(ring_overflow) < 64:
                ring_overflow.append((1, m, b1, b2, -1, -1, m_sm, m_el))

    # 4. 2-bond acyclic cuts (middle core fragment between two acyclic bonds)
    n_ah = len(acyc_halves)
    rem_for_2a = max(0, cleave_budget - len(frags))
    acyc2_limit = len(frags) + max(32, int(0.45 * rem_for_2a))
    for i in range(n_ah):
        if len(frags) >= min(cleave_budget, acyc2_limit):
            break
        b1, m1a, m1b = acyc_halves[i]
        for j in range(i + 1, n_ah):
            if len(frags) >= min(cleave_budget, acyc2_limit):
                break
            b2, m2a, m2b = acyc_halves[j]
            for ma, mb in ((m1a, m2a), (m1a, m2b), (m1b, m2a), (m1b, m2b)):
                inter = ma & mb
                if inter and inter != ma and inter != mb and inter not in seen_masks:
                    seen_masks.add(inter)
                    sm, el_u8 = _mass_elem_from_mask(inter)
                    frags.append((2, inter, b1, b2, -1, -1, sm, el_u8))
                    break

    # 5. 3-bond ring + labile acyclic cuts (deglycosylated / deacylated / demethylated RDA!) — O(1) bitwise!
    # For any acyclic bridge ba=(u,v) with both endpoints inside ring fragment mask rm,
    # rm & ma and rm & mb are guaranteed connected induced subgraphs formed by cutting {b1, b2, ba}.
    for rm, b1, b2 in ring_frags:
        if len(frags) >= cleave_budget:
            break
        for ba, ma, mb in acyc_halves:
            if len(frags) >= cleave_budget:
                break
            if ((rm >> int(bond_u[ba])) & 1) and ((rm >> int(bond_v[ba])) & 1):
                for inter in (rm & ma, rm & mb):
                    if inter and inter != rm and inter not in seen_masks:
                        seen_masks.add(inter)
                        sm, el_u8 = _mass_elem_from_mask(inter)
                        frags.append((4, inter, b1, b2, ba, -1, sm, el_u8))
                        if len(frags) >= cleave_budget:
                            break

    # 6. 3-bond fused-ring cross-cleavages across shared fusion bond b_s (steroids, indoles, flavones, alkaloids)
    if len(frags) < cleave_budget and len(bond_rings) >= 2:
        rsets = [set(rb) for rb in bond_rings if len(rb) <= 7]
        fused_triples: list[tuple[int, int, int, int]] = []
        seen_triples: set[tuple[int, int, int]] = set()
        for i in range(len(rsets)):
            for j in range(i + 1, len(rsets)):
                sh = rsets[i] & rsets[j]
                if len(sh) == 1:
                    bs = next(iter(sh))
                    r1o = sorted(rsets[i] - sh)
                    r2o = sorted(rsets[j] - sh)
                    for b1 in r1o:
                        for b2 in r2o:
                            tri = tuple(sorted((bs, b1, b2)))
                            if tri in seen_triples:
                                continue
                            seen_triples.add(tri)
                            nh = int(bond_is_hetero[bs]) + int(bond_is_hetero[b1]) + int(bond_is_hetero[b2])
                            fused_triples.append((3 - nh, bs, b1, b2))
        fused_triples.sort()
        for _p, bs, b1, b2 in fused_triples[:64]:
            if len(frags) >= cleave_budget:
                break
            u0 = int(bond_u[b1])
            vis = 1 << u0
            stack = [u0]
            sm = 0.0
            el = np.zeros(ELEM_DIM, dtype=np.int16)
            while stack:
                x = stack.pop()
                sm += atom_mass[x]
                el += atom_elem[x]
                for y, eidx in adj[x]:
                    if eidx != bs and eidx != b1 and eidx != b2 and not (vis & (1 << y)):
                        vis |= (1 << y)
                        stack.append(y)
            if vis == 0 or vis == full_mask:
                continue
            comp = full_mask ^ vis
            comp_sm = mol_mass - sm
            comp_el = np.clip(mol_elem_i - el, 0, 255).astype(np.uint8)
            el_u8 = np.clip(el, 0, 255).astype(np.uint8)
            if len(frags) < cleave_budget and vis not in seen_masks:
                seen_masks.add(vis)
                frags.append((4, vis, b1, b2, bs, -1, sm, el_u8))
            if len(frags) < cleave_budget and comp not in seen_masks:
                seen_masks.add(comp)
                frags.append((4, comp, b1, b2, bs, -1, comp_sm, comp_el))

    # 7. Fill any remaining cleavage budget from ring_overflow
    for item in ring_overflow:
        if len(frags) >= cleave_budget:
            break
        if item[1] not in seen_masks:
            seen_masks.add(item[1])
            frags.append(item)

    # 8. Append reserved chemistry-valid parent neutral losses
    frags.extend(valid_losses)
    frags = frags[:max_frags]

    nf = len(frags)
    frag_type = np.zeros(nf, dtype=np.uint8)
    frag_mask_lo = np.zeros(nf, dtype=np.uint64)
    frag_mask_hi = np.zeros(nf, dtype=np.uint64)
    frag_cut_b1 = np.full(nf, -1, dtype=np.int16)
    frag_cut_b2 = np.full(nf, -1, dtype=np.int16)
    frag_cut_b3 = np.full(nf, -1, dtype=np.int16)
    frag_loss_id = np.full(nf, -1, dtype=np.int8)
    frag_mass = np.zeros(nf, dtype=np.float32)
    frag_elem = np.zeros((nf, ELEM_DIM), dtype=np.uint8)

    u64_mask = (1 << 64) - 1
    for idx, (ft, m_int, b1, b2, b3, lid, fm, fe) in enumerate(frags):
        frag_type[idx] = ft
        frag_mask_lo[idx] = m_int & u64_mask
        frag_mask_hi[idx] = (m_int >> 64) & u64_mask
        frag_cut_b1[idx] = b1
        frag_cut_b2[idx] = b2
        frag_cut_b3[idx] = b3
        frag_loss_id[idx] = lid
        frag_mass[idx] = fm
        frag_elem[idx] = fe

    return MolCleavageGraph(
        canonical_smiles=canon,
        n_atoms=n,
        n_bonds=n_bonds,
        n_frags=nf,
        mol_mass=mol_mass,
        mol_elem=mol_elem,
        atom_cat=atom_cat,
        atom_cont=atom_cont,
        bond_u=bond_u,
        bond_v=bond_v,
        bond_cat=bond_cat,
        frag_type=frag_type,
        frag_mask_lo=frag_mask_lo,
        frag_mask_hi=frag_mask_hi,
        frag_cut_b1=frag_cut_b1,
        frag_cut_b2=frag_cut_b2,
        frag_cut_b3=frag_cut_b3,
        frag_loss_id=frag_loss_id,
        frag_mass=frag_mass,
        frag_elem=frag_elem,
    )
