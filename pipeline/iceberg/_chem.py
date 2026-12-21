"""Chemistry constants, vocabularies, and pre-GPU SMILES guards for ICEBERG 2.1.

Derived from coleygroup/ms-pred (MIT License, LICENSE-ms-pred.txt) at commit
e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6:
  - src/ms_pred/common/chem_utils.py (elements, periodic groups, adduct masses/one-hots,
    instrument one-hots, formula dense vectors)
  - src/ms_pred/magma/fragmentation.py (bond weights, MAX_BONDS, MAX_BROKEN_BONDS, MAX_TREE_DEPTH)

Zero external dependencies beyond numpy and RDKit. Safe to bundle in Kaggle code.zip.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import Atom
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

P_TBL = Chem.GetPeriodicTable()

ELECTRON_MASS = 0.00054858
CHEM_FORMULA_SIZE = "([A-Z][a-z]*)([0-9]*)"

VALID_ELEMENTS: list[str] = [
    "C", "N", "P", "O", "S", "Si", "I", "H", "Cl", "F",
    "Br", "B", "Se", "Fe", "Co", "As", "Na", "K",
]
ELEMENT_TO_GROUP: dict[str, int] = {
    "C": 4, "N": 3, "P": 3, "O": 5, "S": 5, "Si": 4, "I": 6, "H": 0,
    "Cl": 6, "F": 6, "Br": 6, "B": 2, "Se": 5, "Fe": 7, "Co": 7,
    "As": 3, "Na": 1, "K": 1,
}
ELEMENT_GROUP_DIM = len(set(ELEMENT_TO_GROUP.values()))  # 8
ELEMENT_GROUP_VECTORS = np.eye(ELEMENT_GROUP_DIM, dtype=np.float32)

VALID_ATOM_NUM = [Atom(el).GetAtomicNum() for el in VALID_ELEMENTS]
CHEM_ELEMENT_NUM = len(VALID_ELEMENTS)  # 18
ELEMENT_DIM = CHEM_ELEMENT_NUM

VALID_MONO_MASSES = np.array(
    [P_TBL.GetMostCommonIsotopeMass(el) for el in VALID_ELEMENTS],
    dtype=np.float64,
)
CHEM_MASSES = VALID_MONO_MASSES[:, None]
ELEMENT_VECTORS = np.eye(CHEM_ELEMENT_NUM, dtype=np.float32)
ELEMENT_TO_MASS = dict(zip(VALID_ELEMENTS, VALID_MONO_MASSES.tolist()))

NORM_VEC = np.array(
    [81, 19, 6, 34, 6, 6, 6, 158, 10, 17, 3, 1, 2, 1, 1, 2, 1, 1],
    dtype=np.float64,
)

MAX_H = 6
MAX_BONDS = 4
MAX_BROKEN_BONDS = 6
MAX_TREE_DEPTH = 3
MAX_HEAVY_ATOMS = 100
MIN_HEAVY_ATOMS = 2

COLLISION_PE_DIM = 64
COLLISION_PE_SCALAR = 10000

element_to_ind: dict[str, int] = dict(zip(VALID_ELEMENTS, range(CHEM_ELEMENT_NUM)))
element_to_position: dict[str, np.ndarray] = dict(zip(VALID_ELEMENTS, ELEMENT_VECTORS))
element_to_group: dict[str, np.ndarray] = {k: ELEMENT_GROUP_VECTORS[v] for k, v in ELEMENT_TO_GROUP.items()}

TYPEW = {
    Chem.rdchem.BondType.AROMATIC: 2,
    Chem.rdchem.BondType.DOUBLE: 2,
    Chem.rdchem.BondType.TRIPLE: 3,
    Chem.rdchem.BondType.SINGLE: 1,
}

_H = ELEMENT_TO_MASS["H"]
_E = ELECTRON_MASS

ion2mass: dict[str, float] = {
    # positive mode
    "[M+H]+": _H - _E,
    "[M+Na]+": ELEMENT_TO_MASS["Na"] - _E,
    "[M+K]+": ELEMENT_TO_MASS["K"] - _E,
    "[M-H2O+H]+": -ELEMENT_TO_MASS["O"] - _H - _E,
    "[M+H-H2O]+": -ELEMENT_TO_MASS["O"] - _H - _E,
    "[M+H3N+H]+": ELEMENT_TO_MASS["N"] + _H * 4 - _E,
    "[M+NH4]+": ELEMENT_TO_MASS["N"] + _H * 4 - _E,
    "[M+H-H3N]+": -ELEMENT_TO_MASS["N"] - _H * 3 - _E,
    "[M+H-CH2O2]+": -ELEMENT_TO_MASS["C"] - ELEMENT_TO_MASS["O"] * 2 - _H - _E,
    "[M]+": -_E,
    "[M-H4O2+H]+": -ELEMENT_TO_MASS["O"] * 2 - _H * 3 - _E,
    "[M+H-2H2O]+": -ELEMENT_TO_MASS["O"] * 2 - _H * 3 - _E,
    # negative mode
    "[M-H]-": -_H + _E,
    "[M+Cl]-": ELEMENT_TO_MASS["Cl"] + _E,
    "[M+CHO2]-": ELEMENT_TO_MASS["C"] + ELEMENT_TO_MASS["O"] * 2 + _H + _E,
    "[M-H2O-H]-": -ELEMENT_TO_MASS["O"] - _H * 3 + _E,
    "[M-H-H2O]-": -ELEMENT_TO_MASS["O"] - _H * 3 + _E,
    "[M-H-CO2]-": -ELEMENT_TO_MASS["C"] - ELEMENT_TO_MASS["O"] * 2 - _H + _E,
}

ion2onehot_pos: dict[str, int] = {
    "[M+H]+": 0,
    "[M+Na]+": 1,
    "[M+K]+": 2,
    "[M-H2O+H]+": 3,
    "[M+H-H2O]+": 3,
    "[M+H3N+H]+": 4,
    "[M+NH4]+": 4,
    "[M]+": 5,
    "[M-H4O2+H]+": 6,
    "[M+H-2H2O]+": 6,
    "[M+H-H3N]+": 7,
    "[M-H3N+H]+": 7,
    "[M-NH3+H]+": 7,
    "[M+H-NH3]+": 7,
    "[M+H-CH2O2]+": 8,
    "[M+CHO2]-": 9,
    "[M-H]-": 10,
    "[M+Cl]-": 11,
    "[M-H2O-H]-": 12,
    "[M-H-H2O]-": 12,
    "[M-H-CO2]-": 13,
}

# Exact multihot properties reproducing msg_all checkpoints' (14, 22) adduct_embedder bit-for-bit.
# Note: in ms-pred chem_utils.py, "+NH3" does not match "[M+H3N+H]+"/"[M+NH4]+" before alias expansion,
# so only 8 extra property indices {0..7} appear in the 14-row base table (14 + 8 = 22).
ion_pos2extra_multihot: dict[int, set[int]] = {v: set() for v in ion2onehot_pos.values()}
for _k, _v in ion2onehot_pos.items():
    _ion_mode = _k[-1]
    _core = _k.strip(_ion_mode).strip("[M").strip("]")
    _ions: list[str] = []
    for _a, _i in enumerate(_core.split("+")):
        if _i:
            if _a != 0:
                _i = "+" + _i
            for _b, _j in enumerate(_i.split("-")):
                if _j:
                    _ions.append(_j if _b == 0 else "-" + _j)
    ion_pos2extra_multihot[_v].add(0 if _ion_mode == "+" else 1)
    if "+Na" in _ions or "+K" in _ions:
        ion_pos2extra_multihot[_v].add(2)
    if "+H" in _ions:
        ion_pos2extra_multihot[_v].add(3)
    if "-H" in _ions:
        ion_pos2extra_multihot[_v].add(4)
    if "+Cl" in _ions:
        ion_pos2extra_multihot[_v].add(5)
    if "-H2O" in _ions or "-H4O2" in _ions or "-2H2O" in _ions:
        ion_pos2extra_multihot[_v].add(6)
    if "-CO2" in _ions:
        ion_pos2extra_multihot[_v].add(7)

# Pipeline canonical spelling aliases -> ms-pred chem_utils spellings
ADDUCT_ALIASES: dict[str, str] = {
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H3N+H]+": "[M+NH4]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M+H-2H2O]+": "[M-H4O2+H]+",
}

# Canonical pipeline adducts supported by ICEBERG timsTOF multi-adduct
TARGET_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
)

EXTENDED_ADDUCTS: tuple[str, ...] = TARGET_ADDUCTS + (
    "[M-2H2O+H]+",
    "[M]+",
    "[M-H2O-H]-",
    "[M+CHO2]-",
    "[M-H4O2+H]+",
)

# Adducts whose unshifted (adduct-lost) channel legitimately loses the adduct at depth 0
# (e.g., [M+NH4]+ -> [M+H]+ at k=+1, [M+CH2O2-H]- -> [M-H]- at k=-1, [M+Cl]- -> [M-H]- at k=-1).
ROOT_ADDUCT_LOSS_POS_IDS: frozenset[int] = frozenset({
    ion2onehot_pos["[M+NH4]+"],
    ion2onehot_pos["[M+Na]+"],
    ion2onehot_pos["[M+K]+"],
})
ROOT_ADDUCT_LOSS_NEG_IDS: frozenset[int] = frozenset({
    ion2onehot_pos["[M+CHO2]-"],
    ion2onehot_pos["[M+Cl]-"],
})

BASE_INSTRUMENTS: tuple[str, ...] = ("Orbitrap", "QTOF", "IT-FT", "Unknown")
TIMSTOF_INSTRUMENTS: tuple[str, ...] = ("Orbitrap", "QTOF", "IT-FT", "Unknown", "timsTOF")
instrument2onehot_pos: dict[str, int] = {name: i for i, name in enumerate(BASE_INSTRUMENTS)}
instrument2onehot_pos_timstof: dict[str, int] = {name: i for i, name in enumerate(TIMSTOF_INSTRUMENTS)}

HEAVY_ELEMENTS = ("C", "N", "P", "O", "S", "Si", "I", "Cl", "F", "Br", "B", "Se", "Fe", "Co", "As", "Na", "K")
MODEL_ATOMIC_NUMBERS = frozenset(P_TBL.GetAtomicNumber(e) for e in ("H", *HEAVY_ELEMENTS))


def normalize_iceberg_adduct(adduct: str) -> str:
    """Map canonical pipeline adduct spellings (e.g. '[M+CH2O2-H]-') into ms-pred's adduct vocabulary."""
    mapped = ADDUCT_ALIASES.get(str(adduct), str(adduct))
    if mapped not in ion2onehot_pos or mapped not in ion2mass:
        raise ValueError(f"unsupported ICEBERG adduct {adduct!r}")
    return mapped


def normalize_iceberg_instrument(instrument: str | None, timstof_conditioning: bool = True) -> str:
    """Map an instrument label into ICEBERG's vocabulary."""
    if not instrument:
        return "Unknown"
    s = str(instrument).strip()
    if s in instrument2onehot_pos_timstof:
        if s == "timsTOF" and not timstof_conditioning:
            return "QTOF"
        return s
    low = s.lower()
    if "timstof" in low or low == "tof":
        return "timsTOF" if timstof_conditioning else "QTOF"
    if "qtof" in low or "q-tof" in low or "zenotof" in low:
        return "QTOF"
    if "orbitrap" in low or "qft" in low or "exactive" in low or "exploris" in low or "lumos" in low:
        return "Orbitrap"
    if "itft" in low or "it-ft" in low or "fticr" in low or "ion trap" in low or "iontrap" in low:
        return "IT-FT"
    return "Unknown"


def is_positive_adduct(adduct_str: str) -> bool:
    return str(adduct_str)[-1] == "+"


def formula_to_dense(chem_formula: str) -> np.ndarray:
    vec = np.zeros(CHEM_ELEMENT_NUM, dtype=np.float32)
    for chem_symbol, num in re.findall(CHEM_FORMULA_SIZE, chem_formula):
        if chem_symbol not in element_to_ind:
            raise ValueError(f"unsupported element {chem_symbol!r} in formula {chem_formula!r}")
        vec[element_to_ind[chem_symbol]] += 1 if num == "" else int(num)
    return vec


def form_from_smi(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    m = re.findall(r"^([^\+,^\-]*)", CalcMolFormula(mol))
    return m[0] if m else None


def normalize_smiles(smiles: str) -> str | None:
    """Normalize SMILES (strip stereochemistry, remove explicit Hs, check valid elements & size)."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if any(a.GetAtomicNum() not in MODEL_ATOMIC_NUMBERS for a in mol.GetAtoms()):
        return None
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    if mol.GetNumAtoms() > MAX_HEAVY_ATOMS:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:  # noqa: BLE001
        return None


def simulable_smiles(
    smiles: str,
    adduct: str = "[M+H]+",
    min_atoms: int = MIN_HEAVY_ATOMS,
    max_atoms: int = MAX_HEAVY_ATOMS,
) -> str | None:
    """Return canonical ICEBERG SMILES if `smiles` is safe for CPU/CUDA ICEBERG inference, else None.

    Pre-GPU safety guards (matching pipeline/glacier/timstof.py):
    - valid supported adduct;
    - parsable SMILES, valid elements only, single connected component (no salts '.');
    - heavy-atom count in [min_atoms, max_atoms] and >= 1 covalent bond;
    - per-atom hydrogen count strictly in [0, MAX_H - 1] (prevents one-hot index error);
    - all bonds in {SINGLE, DOUBLE, TRIPLE, AROMATIC} and RDKit-kekulizable.
    """
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    normalize_iceberg_adduct(adduct)
    canon = normalize_smiles(smiles)
    if canon is None or "." in canon:
        return None
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None
    n_atoms = mol.GetNumAtoms()
    if n_atoms < int(min_atoms) or n_atoms > int(max_atoms) or mol.GetNumBonds() < 1:
        return None
    if len(Chem.GetMolFrags(mol)) != 1:
        return None
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in element_to_ind:
            return None
        hs = int(atom.GetNumImplicitHs() + atom.GetNumExplicitHs())
        if hs < 0 or hs >= MAX_H:
            return None
    for bond in mol.GetBonds():
        if bond.GetBondType() not in TYPEW:
            return None
    try:
        Chem.Kekulize(Chem.Mol(mol), clearAromaticFlags=True)
    except Exception:  # noqa: BLE001
        return None
    return canon


def build_adduct_embedder(embed_elem_group: bool = True) -> np.ndarray:
    """Build exact (14, 22) (or (14, 14)) adduct embedding matrix matching ms-pred ICEBERG 2.1."""
    adduct_types = len(set(ion2onehot_pos.values()))
    onehot = np.eye(adduct_types, dtype=np.float32)
    if not embed_elem_group:
        return onehot
    adduct_modes = len({j for vals in ion_pos2extra_multihot.values() for j in vals})
    multihot = np.zeros((adduct_types, adduct_modes), dtype=np.float32)
    for i in range(adduct_types):
        for j in ion_pos2extra_multihot[i]:
            multihot[i, j] = 1.0
    return np.concatenate([onehot, multihot], axis=-1)


def build_instrument_embedder(timstof_conditioning: bool = False) -> np.ndarray:
    """Build instrument embedding matrix.

    - `timstof_conditioning=False`: (4, 4) identity for (Orbitrap, QTOF, IT-FT, Unknown).
    - `timstof_conditioning=True`: (5, 5) where row 4 (timsTOF) is [0, 1, 0, 0, 1]
      (QTOF base + is_timstof flag), so zero-initializing the 5th input column gives
      exact step-0 parity timsTOF == QTOF with pretrained MassSpecGym weights.
    """
    if not timstof_conditioning:
        return np.eye(len(BASE_INSTRUMENTS), dtype=np.float32)
    mat = np.zeros((len(TIMSTOF_INSTRUMENTS), len(TIMSTOF_INSTRUMENTS)), dtype=np.float32)
    mat[:4, :4] = np.eye(4, dtype=np.float32)
    mat[4, instrument2onehot_pos["QTOF"]] = 1.0
    mat[4, 4] = 1.0
    return mat


def mol_atom_info(smiles: str) -> dict[str, Any]:
    """Extract kekulized per-atom & per-bond arrays for one canonical ICEBERG SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise RuntimeError(f"Invalid molecule SMILES: {smiles!r}")
    Chem.Kekulize(mol, clearAromaticFlags=True)
    n_atoms = mol.GetNumAtoms()
    atom_symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    atom_hs = np.array([a.GetNumImplicitHs() + a.GetNumExplicitHs() for a in mol.GetAtoms()], dtype=np.int64)
    atom_weights = np.array(
        [
            ELEMENT_TO_MASS[sym] if a.GetIsotope() == 0 else P_TBL.GetMassForIsotope(sym, a.GetIsotope())
            for sym, a in zip(atom_symbols, mol.GetAtoms())
        ],
        dtype=np.float64,
    )
    atom_weights_h = atom_hs * ELEMENT_TO_MASS["H"] + atom_weights
    bonds: list[tuple[int, int]] = []
    bond_types: list[int] = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = TYPEW[b.GetBondType()]
        bonds.append((u, v))
        bond_types.append(bt)
    root_form_vec = np.zeros(CHEM_ELEMENT_NUM, dtype=np.float32)
    for sym in atom_symbols:
        root_form_vec[element_to_ind[sym]] += 1.0
    root_form_vec[element_to_ind["H"]] = float(atom_hs.sum())
    return {
        "smiles": smiles,
        "natoms": n_atoms,
        "atom_symbols": atom_symbols,
        "atom_hs": atom_hs,
        "total_hs": int(atom_hs.sum()),
        "atom_weights_h": atom_weights_h,
        "full_weight": float(atom_weights_h.sum()),
        "bonds": np.array(bonds, dtype=np.int64).reshape(-1, 2),
        "bond_types": np.array(bond_types, dtype=np.int64),
        "root_form_vec": root_form_vec,
    }
