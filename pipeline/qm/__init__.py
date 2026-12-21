"""Clean-room quantum-mechanics / neural-DFT modules (`MIT` `AIMNet2` only).

Shared across `QM-01` (mobile-proton & deprotonation Boltzmann), `QM-02` (inverse cleavage
enthalpy, bond stiffness, Fukui indices), and `QM-03` (alkali chelation & dehydration).

Provenance & safety invariants:
  - Uses ONLY `MIT`-licensed `aimnet` (`isayevlab/aimnetcentral`: `aimnet2`, `aimnet2_2025`,
    `aimnet2-nse`), `0%` NIST, pure DFT.
  - Every SMILES passes through `Chem.RemoveStereochemistry(mol)` before 3D conformer generation.
  - Zero imports from `pipeline.results.*` or `legacy-pipeline`.
  - Strict CASMI lock on all `dev04` shortlist extraction helpers.
"""
from __future__ import annotations

EV_TO_KCAL_MOL: float = 23.06054783061903
ALLOWED_AIMNET_MODELS: frozenset[str] = frozenset({
    "aimnet2",
    "aimnet2_2025",
    "aimnet2-nse",
})
ALLOWED_ELEMENTS_Z: frozenset[int] = frozenset({
    1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53,
})

__all__ = [
    "EV_TO_KCAL_MOL",
    "ALLOWED_AIMNET_MODELS",
    "ALLOWED_ELEMENTS_Z",
]
