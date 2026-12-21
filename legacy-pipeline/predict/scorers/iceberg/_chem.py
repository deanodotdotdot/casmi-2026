"""Chemistry constants and helpers ICEBERG's inference reads.

Derived from ms-pred (https://github.com/coleygroup/ms-pred, MIT, LICENSE-ms-pred.txt) at revision
fc25cec6 (branch fix-deps, the revision FOAM's README installs; its inference code equals 3d08224, the commit that added
the MassSpecGym configs which trained the checkpoints): src/ms_pred/common/chem_utils.py (the element, adduct and
instrument vocabularies, formula_to_dense, vec_to_formula, uncharged_formula / form_from_smi, canonical_mol_from_inchi,
rm_stereo, inchi_from_smiles, smiles_from_inchi, is_positive_adduct). Only what inference reaches is kept; values are
copied unchanged.

One change, forced by the RDKit pin: canonical_mol_from_inchi used MolVS's TautomerCanonicalizer (two transforms) when
RDKit still shipped rdkit.Chem.MolStandardize.tautomer (the checkpoints were trained in ms-pred's conda environment,
rdkit 2021.03), else RDKit's TautomerEnumerator. RDKit 2026.03.3 has no MolVS module, so the second branch runs, as it
does in ms-pred itself under any current RDKit (results/rankers/iceberg/README.md, "Deviations").
"""
from __future__ import annotations

import re

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

P_TBL = Chem.GetPeriodicTable()
ELECTRON_MASS = 0.00054858
CHEM_FORMULA_SIZE = "([A-Z][a-z]*)([0-9]*)"
VALID_ELEMENTS = ["C", "N", "P", "O", "S", "Si", "I", "H", "Cl", "F", "Br", "B", "Se", "Fe", "Co", "As", "Na", "K"]
ELEMENT_TO_GROUP = {"C": 4, "N": 3, "P": 3, "O": 5, "S": 5, "Si": 4, "I": 6, "H": 0, "Cl": 6, "F": 6, "Br": 6, "B": 2,
                    "Se": 5, "Fe": 7, "Co": 7, "As": 3, "Na": 1, "K": 1}
ELEMENT_GROUP_DIM = len(set(ELEMENT_TO_GROUP.values()))
ELEMENT_GROUP_VECTORS = np.eye(ELEMENT_GROUP_DIM)
VALID_MONO_MASSES = np.array([P_TBL.GetMostCommonIsotopeMass(i) for i in VALID_ELEMENTS])
CHEM_MASSES = VALID_MONO_MASSES[:, None]
ELEMENT_VECTORS = np.eye(len(VALID_ELEMENTS))
ELEMENT_TO_MASS = dict(zip(VALID_ELEMENTS, CHEM_MASSES.squeeze()))
ELEMENT_DIM = len(ELEMENT_VECTORS[0])
COLLISION_PE_DIM = 64
COLLISION_PE_SCALAR = 10000
NORM_VEC = np.array([81, 19, 6, 34, 6, 6, 6, 158, 10, 17, 3, 1, 2, 1, 1, 2, 1, 1])
MAX_H = 6
element_to_ind = dict(zip(VALID_ELEMENTS, np.arange(len(VALID_ELEMENTS))))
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
    "[M]+": 0 - _E,
    "[M-H4O2+H]+": -ELEMENT_TO_MASS["O"] * 2 - _H * 3 - _E,
    "[M+H-2H2O]+": -ELEMENT_TO_MASS["O"] * 2 - _H * 3 - _E,
    "[M-H]-": -_H + _E,
    "[M+Cl]-": ELEMENT_TO_MASS["Cl"] + _E,
    "[M-H2O-H]-": -ELEMENT_TO_MASS["O"] - _H * 3 + _E,
    "[M-H-H2O]-": -ELEMENT_TO_MASS["O"] - _H * 3 + _E,
    "[M-H-CO2]-": -ELEMENT_TO_MASS["C"] - ELEMENT_TO_MASS["O"] * 2 - _H + _E,
}
ion2onehot_pos = {"[M+H]+": 0, "[M+Na]+": 1, "[M+K]+": 2, "[M-H2O+H]+": 3, "[M+H-H2O]+": 3, "[M+H3N+H]+": 4, "[M+NH4]+": 4,
                  "[M]+": 5, "[M-H4O2+H]+": 6, "[M+H-2H2O]+": 6, "[M-H]-": 7, "[M+Cl]-": 8, "[M-H2O-H]-": 9, "[M-H-H2O]-": 9,
                  "[M-H-CO2]-": 10}
instrument2onehot_pos = {"Orbitrap": 0, "QTOF": 1}


def is_positive_adduct(adduct_str: str) -> bool:
    return adduct_str[-1] == "+"


def formula_to_dense(chem_formula: str) -> np.ndarray:
    total_onehot = []
    for chem_symbol, num in re.findall(CHEM_FORMULA_SIZE, chem_formula):
        num = 1 if num == "" else int(num)
        one_hot = element_to_position[chem_symbol].reshape(1, -1)
        total_onehot.append(np.repeat(one_hot, repeats=num, axis=0))
    if len(total_onehot) == 0:
        return np.zeros(len(element_to_position))
    return np.vstack(total_onehot).sum(0)


def vec_to_formula(form_vec) -> str:
    build_str = ""
    for i in np.argwhere(form_vec > 0).flatten():
        el = VALID_ELEMENTS[i]
        ct = int(form_vec[i])
        build_str = build_str + (f"{el}{ct}" if ct > 1 else f"{el}")
    return build_str


def form_from_smi(smi: str) -> str | None:
    """uncharged_formula(smi, mol_type="smiles")."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return re.findall(r"^([^\+,^\-]*)", CalcMolFormula(mol))[0]


_TE = None


def canonical_mol_from_inchi(inchi: str):
    """MolFromInchi, then RDKit's tautomer canonicalisation (ms-pred's branch for an RDKit without MolVS)."""
    global _TE
    mol = Chem.MolFromInchi(inchi)
    if mol is None:
        return None
    if _TE is None:
        from rdkit.Chem.MolStandardize.rdMolStandardize import TautomerEnumerator
        _TE = TautomerEnumerator()
    return _TE.Canonicalize(mol)


def rm_stereo(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def inchi_from_smiles(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    return "" if mol is None else Chem.MolToInchi(mol)


def smiles_from_inchi(inchi: str) -> str:
    mol = canonical_mol_from_inchi(inchi)
    return "" if mol is None else Chem.MolToSmiles(mol)


MAX_ATOMS = 100  # a guard of this port (not in ms-pred): larger molecules are not simulated (as the GLACIER port)


def root_smiles(smi: str) -> str | None:
    """The SMILES ICEBERG simulates for `smi` (JointModel.predict_mol with canonical_root_smi=False): stereochemistry
    removed, then round-tripped through InChI with the tautomer canonicalised. None when that fails (ms-pred would pass on
    an empty string) or when the molecule holds an element outside VALID_ELEMENTS (ms-pred raises a KeyError) or more than
    MAX_ATOMS heavy atoms."""
    if not isinstance(smi, str) or not smi:
        return None
    try:
        s = rm_stereo(smi)
        if s is None:
            return None
        inchi = inchi_from_smiles(s)
        if not inchi:
            return None
        out = smiles_from_inchi(inchi)
    except Exception:  # RDKit raises on a few exotic inputs; such a molecule is not simulated
        return None
    if not out:
        return None
    mol = Chem.MolFromSmiles(out)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > MAX_ATOMS:
        return None
    if any(a.GetSymbol() not in ELEMENT_TO_MASS for a in mol.GetAtoms()):
        return None
    return out
