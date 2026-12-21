"""ICEBERG 2.1 pure-PyTorch two-stage forward MS/MS simulator (timsTOF + multi-adduct).

Vendored from coleygroup/ms-pred (MIT License, LICENSE-ms-pred.txt) at commit
e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6 and rewritten in pure PyTorch (torch, numpy,
scipy, RDKit, pyarrow only — ZERO dgl, torch_scatter, pygmtools, einops, or Lightning).

Supports all 8+ competition adducts natively (`[M+H]+`, `[M+Na]+`, `[M+K]+`, `[M+NH4]+`,
`[M-H2O+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`) and timsTOF instrument conditioning
with exact step-0 `timsTOF == QTOF` parity to MassSpecGym-trained `msg_all` checkpoints.
"""
from __future__ import annotations

from ._chem import (
    EXTENDED_ADDUCTS,
    TARGET_ADDUCTS,
    TIMSTOF_INSTRUMENTS,
    mol_atom_info,
    normalize_iceberg_adduct,
    normalize_iceberg_instrument,
    normalize_smiles,
    simulable_smiles,
)
from ._model import (
    IcebergGen,
    IcebergInten,
    IcebergJoint,
    IcebergSimulation,
    STORE_TOP,
    load_checkpoint,
    merge_rows,
    simulate,
    strongest,
)

__all__ = [
    "EXTENDED_ADDUCTS",
    "TARGET_ADDUCTS",
    "TIMSTOF_INSTRUMENTS",
    "STORE_TOP",
    "IcebergGen",
    "IcebergInten",
    "IcebergJoint",
    "IcebergSimulation",
    "load_checkpoint",
    "merge_rows",
    "mol_atom_info",
    "normalize_iceberg_adduct",
    "normalize_iceberg_instrument",
    "normalize_smiles",
    "simulate",
    "simulable_smiles",
    "strongest",
]
