"""Chemistry constants and helpers GLACIER's inference reads.

Derived from ms-pred (https://github.com/coleygroup/ms-pred, MIT, LICENSE-ms-pred.txt) at revision
708148c2a8eb0c32120644436fefd2fe90cd2214: src/ms_pred/common/chem_utils.py (the element, adduct and instrument
vocabularies, formula_to_dense, uncharged_formula / form_from_smi, is_positive_adduct) and
src/ms_pred/magma/fragmentation.py (the parts of FragmentEngine.__init__ the model reads: atom symbols, hydrogens,
masses). And from MIST (https://github.com/coleygroup/MIST, MIT, LICENSE-MIST.txt) at 48e339b:
src/mist/data/simulation_utils.py (normalize_glacier_smiles). Only what inference reaches is kept; values are copied
unchanged.
"""
from __future__ import annotations

import re

import numpy as np
from rdkit import Chem
from rdkit.Chem import Atom, BondStereo
from rdkit.Chem.rdchem import BondType, ChiralType, HybridizationType
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

P_TBL = Chem.GetPeriodicTable()
ELECTRON_MASS = 0.00054858
CHEM_FORMULA_SIZE = "([A-Z][a-z]*)([0-9]*)"
VALID_ELEMENTS = ["C", "N", "P", "O", "S", "Si", "I", "H", "Cl", "F", "Br", "B", "Se", "Fe", "Co", "As", "Na", "K"]
ELEMENT_TO_GROUP = {"C": 4, "N": 3, "P": 3, "O": 5, "S": 5, "Si": 4, "I": 6, "H": 0, "Cl": 6, "F": 6, "Br": 6, "B": 2,
                    "Se": 5, "Fe": 7, "Co": 7, "As": 3, "Na": 1, "K": 1}
ELEMENT_GROUP_DIM = len(set(ELEMENT_TO_GROUP.values()))
ELEMENT_GROUP_VECTORS = np.eye(ELEMENT_GROUP_DIM)
VALID_ATOM_NUM = [Atom(i).GetAtomicNum() for i in VALID_ELEMENTS]
VALID_BOND_STEREO = [BondStereo.STEREONONE, BondStereo.STEREOANY, BondStereo.STEREOZ, BondStereo.STEREOE]
COMMON_BOND_TYPES = [BondType.SINGLE, BondType.DOUBLE, BondType.TRIPLE, BondType.AROMATIC]
COMMON_HYBRIDIZATION = [HybridizationType.SP, HybridizationType.SP2, HybridizationType.SP3, HybridizationType.SP3D,
                        HybridizationType.SP3D2]
COMMON_CHIRALITY = [ChiralType.CHI_UNSPECIFIED, ChiralType.CHI_TETRAHEDRAL_CW, ChiralType.CHI_TETRAHEDRAL_CCW,
                    ChiralType.CHI_OTHER]
COMMON_MAX_HYDROGEN_COUNTS = 4
COMMON_RING_SIZES = list(range(3, 9))
MAX_ABS_FORMAL_CHARGE = 2
MAX_COMMON_DEGREE = 5
VALID_MONO_MASSES = np.array([P_TBL.GetMostCommonIsotopeMass(i) for i in VALID_ELEMENTS])
CHEM_MASSES = VALID_MONO_MASSES[:, None]
ELEMENT_VECTORS = np.eye(len(VALID_ELEMENTS))
ELEMENT_TO_MASS = dict(zip(VALID_ELEMENTS, CHEM_MASSES.squeeze()))
COLLISION_PE_DIM = 64
COLLISION_PE_SCALAR = 10000
NORM_VEC = np.array([81, 19, 6, 34, 6, 6, 6, 158, 10, 17, 3, 1, 2, 1, 1, 2, 1, 1])
element_to_position = dict(zip(VALID_ELEMENTS, ELEMENT_VECTORS))
element_to_group = {k: ELEMENT_GROUP_VECTORS[v] for k, v in ELEMENT_TO_GROUP.items()}

_H, _E = ELEMENT_TO_MASS["H"], ELECTRON_MASS
ion2mass = {
    "[M+H]+": _H - _E,
    "[M+Na]+": ELEMENT_TO_MASS["Na"] - _E,
    "[M+K]+": ELEMENT_TO_MASS["K"] - _E,
    "[M-H2O+H]+": -ELEMENT_TO_MASS["O"] - _H - _E,
    "[M+H-H2O]+": -ELEMENT_TO_MASS["O"] - _H - _E,
    "[M+H3N+H]+": ELEMENT_TO_MASS["N"] + _H * 4 - _E,
    "[M+NH4]+": ELEMENT_TO_MASS["N"] + _H * 4 - _E,
    "[M+H-H3N]+": -ELEMENT_TO_MASS["N"] * 1 - _H * 3 - _E,
    "[M+H-CH2O2]+": -ELEMENT_TO_MASS["C"] - ELEMENT_TO_MASS["O"] * 2 - _H - _E,
    "[M]+": 0 - _E,
    "[M-H4O2+H]+": -ELEMENT_TO_MASS["O"] * 2 - _H * 3 - _E,
    "[M+H-2H2O]+": -ELEMENT_TO_MASS["O"] * 2 - _H * 3 - _E,
    "[M-H]-": -_H + _E,
    "[M+Cl]-": ELEMENT_TO_MASS["Cl"] + _E,
    "[M+CHO2]-": ELEMENT_TO_MASS["C"] + ELEMENT_TO_MASS["O"] * 2 + _H + _E,
    "[M-H2O-H]-": -ELEMENT_TO_MASS["O"] - _H * 3 + _E,
    "[M-H-H2O]-": -ELEMENT_TO_MASS["O"] - _H * 3 + _E,
    "[M-H-CO2]-": -ELEMENT_TO_MASS["C"] - ELEMENT_TO_MASS["O"] * 2 - _H + _E,
}
ion2onehot_pos = {
    "[M+H]+": 0, "[M+Na]+": 1, "[M+K]+": 2, "[M-H2O+H]+": 3, "[M+H-H2O]+": 3, "[M+H3N+H]+": 4, "[M+NH4]+": 4, "[M]+": 5,
    "[M-H4O2+H]+": 6, "[M+H-2H2O]+": 6, "[M+H-H3N]+": 7, "[M-H3N+H]+": 7, "[M-NH3+H]+": 7, "[M+H-NH3]+": 7,
    "[M+H-CH2O2]+": 8, "[M+CHO2]-": 9, "[M-H]-": 10, "[M+Cl]-": 11, "[M-H2O-H]-": 12, "[M-H-H2O]-": 12, "[M-H-CO2]-": 13,
}
ion_pos2extra_multihot = {v: set() for v in ion2onehot_pos.values()}
for _k, _v in ion2onehot_pos.items():  # chem_utils.py's parse of the adduct strings, unchanged
    _ion_mode = _k[-1]
    _k = _k.strip(_ion_mode).strip("[M").strip("]")
    _ions = []
    for _a, _i in enumerate(_k.split("+")):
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
    if "+NH3" in _ions:
        ion_pos2extra_multihot[_v].add(8)
instrument2onehot_pos = {"Orbitrap": 0, "QTOF": 1, "IT-FT": 2, "Unknown": 3}

# MIST's simulation_utils: the atoms the model knows and its size limit
HEAVY_ELEMENTS = ("C", "N", "P", "O", "S", "Si", "I", "Cl", "F", "Br", "B", "Se", "Fe", "Co", "As", "Na", "K")
MODEL_ATOMIC_NUMBERS = {P_TBL.GetAtomicNumber(e) for e in ("H", *HEAVY_ELEMENTS)}
MAX_HEAVY_ATOMS = 100


def is_positive_adduct(adduct_str: str) -> bool:
    return adduct_str[-1] == "+"


def formula_to_dense(chem_formula: str) -> np.ndarray:
    total_onehot = []
    for chem_symbol, num in re.findall(CHEM_FORMULA_SIZE, chem_formula):
        num = 1 if num == "" else int(num)
        total_onehot.append(np.repeat(element_to_position[chem_symbol].reshape(1, -1), repeats=num, axis=0))
    if len(total_onehot) == 0:
        return np.zeros(len(element_to_position))
    return np.vstack(total_onehot).sum(0)


def form_from_smi(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return re.findall(r"^([^\+,^\-]*)", CalcMolFormula(mol))[0]


def normalize_smiles(smiles: str) -> str | None:
    """MIST's normalize_glacier_smiles, returning None where it raises: unparsable, an atom outside the model's
    elements, more than 100 heavy atoms."""
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")  # ms-pred's common silences RDKit on import
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    if any(a.GetAtomicNum() not in MODEL_ATOMIC_NUMBERS for a in mol.GetAtoms()):
        return None
    mol = Chem.RemoveHs(mol)
    if mol.GetNumAtoms() > MAX_HEAVY_ATOMS:
        return None
    try:
        return Chem.MolToSmiles(mol)
    except Exception:  # noqa: BLE001
        return None


class AtomTable:
    """FragmentEngine.__init__'s per-atom arrays for a canonical SMILES (mol_str_canonicalized=True): the molecule
    parsed and kekulized; atom symbols; explicit plus implicit hydrogens per atom and their total; atom masses (the
    isotope's when labelled) plus the hydrogens'."""

    def __init__(self, smiles: str):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise RuntimeError(f"Invalid molecule encountered. SMILES: {smiles}")
        Chem.Kekulize(mol, clearAromaticFlags=True)
        self.atom_symbols = [a.GetSymbol() for a in mol.GetAtoms()]
        self.atom_hs = np.array([a.GetNumImplicitHs() + a.GetNumExplicitHs() for a in mol.GetAtoms()])
        self.total_hs = self.atom_hs.sum()
        self.atom_weights = np.array([ELEMENT_TO_MASS[s] if a.GetIsotope() == 0 else P_TBL.GetMassForIsotope(a.GetSymbol(), a.GetIsotope())
                                      for s, a in zip(self.atom_symbols, mol.GetAtoms())])
        self.atom_weights_h = self.atom_hs * ELEMENT_TO_MASS["H"] + self.atom_weights
