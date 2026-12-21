"""Stereo-stripped 4,262-bit and 6,144-bit molecular fingerprint featurizers for PG-03.

Targets:
  - Standard 4,262-bit target (matching `w13_unified_timstof_pack/manifest.json`):
      * Morgan-4096 (radius=2, includeChirality=False, countSimulation=False) -> 4,096 bits
      * MACCS-166 (1-indexed RDKit MACCS keys 1..166, excluding always-zero bit 0) -> 166 bits
      Total = 4,262 bits.
  - Augmented 6,144-bit target:
      * Standard 4,262 bits
      * Morgan-1024 (radius=3, includeChirality=False, countSimulation=False) -> 1,024 bits
      * TopologicalTorsion-512 (includeChirality=False, countSimulation=False) -> 512 bits
      * Explicit ring-system / functional-group / heteroatom-distance count bits -> 346 bits
        (87 ring-system + 135 functional-group + 112 heteroatom-distance + 12 hybridization/branching)
      Total = 4,262 + 1,024 + 512 + 346 = 6,144 bits.

Every molecule is explicitly stereo-stripped (`Chem.RemoveStereochemistry`) before featurization.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

STANDARD_BITS = 4262
MORGAN_R2_BITS = 4096
MACCS_BITS = 166
MORGAN_R3_BITS = 1024
TORSION_BITS = 512
EXPLICIT_COUNT_BITS = 346
AUGMENTED_BITS = STANDARD_BITS + MORGAN_R3_BITS + TORSION_BITS + EXPLICIT_COUNT_BITS
assert AUGMENTED_BITS == 6144

_MORGAN_R2_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=MORGAN_R2_BITS, includeChirality=False, countSimulation=False
)
_MORGAN_R3_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=3, fpSize=MORGAN_R3_BITS, includeChirality=False, countSimulation=False
)
_TORSION_GEN = rdFingerprintGenerator.GetTopologicalTorsionGenerator(
    fpSize=TORSION_BITS, includeChirality=False, countSimulation=False
)

# 35 functional-group SMARTS patterns with thermometer thresholds totaling 135 bits
_FG_SPECS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("phenolic_oh", "[OX2H][c]", (1, 2, 3, 4)),
    ("aliphatic_oh", "[OX2H][CX4]", (1, 2, 3, 4, 5)),
    ("primary_oh", "[OX2H][CH2][CX4]", (1, 2, 3)),
    ("secondary_oh", "[OX2H][CH1]([CX4])[CX4]", (1, 2, 3, 4)),
    ("tertiary_oh", "[OX2H][C;X4;H0]([C])([C])[C]", (1, 2, 3)),
    ("carboxylic_acid", "[CX3](=O)[OX2H1]", (1, 2, 3)),
    ("ester", "[#6][CX3](=O)[OX2H0][#6]", (1, 2, 3, 4)),
    ("lactone", "[#6;R][CX3;R](=O)[OX2H0;R][#6;R]", (1, 2, 3)),
    ("ketone", "[#6][CX3](=O)[#6]", (1, 2, 3, 4)),
    ("aldehyde", "[CX3H1](=O)[#6]", (1, 2)),
    ("aliphatic_ether", "[OD2]([CX4])[CX4]", (1, 2, 3, 4, 5)),
    ("aryl_ether", "[OD2]([c])[#6]", (1, 2, 3, 4)),
    ("methoxy", "[OX2H0][CH3]", (1, 2, 3, 4)),
    ("epoxide", "[OX2r3]1[#6r3][#6r3]1", (1, 2)),
    ("acetal_ketal", "[CX4]([OX2])([OX2])[#6,#1]", (1, 2, 3, 4)),
    ("methylenedioxy", "[OX2;R][CH2;R][OX2;R]", (1, 2)),
    ("primary_amine", "[NX3;H2;!$(NC=O)]", (1, 2, 3)),
    ("secondary_amine", "[NX3;H1;!$(NC=O)]([#6])[#6]", (1, 2, 3)),
    ("tertiary_amine", "[NX3;H0;!$(NC=O)]([#6])([#6])[#6]", (1, 2, 3)),
    ("amide", "[NX3][CX3](=[OX1])[#6]", (1, 2, 3, 4)),
    ("lactam", "[NX3;R][CX3;R](=[OX1])[#6;R]", (1, 2)),
    ("nitrile", "[NX1]#[CX2]", (1, 2)),
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]", (1, 2)),
    ("imine", "[CX3]=[NX2]", (1, 2, 3)),
    ("urea_carbamate", "[NX3][CX3](=[OX1])[NX3,OX2]", (1, 2)),
    ("sulfonamide", "[SX4](=[OX1])(=[OX1])[NX3]", (1, 2)),
    ("sulfoxide_sulfone", "[SX3,SX4](=[OX1])", (1, 2)),
    ("thiol_thioether", "[SX2H1,SX2H0]", (1, 2)),
    ("phosphate", "[PX4](=[OX1])([OX2])([OX2])[OX2]", (1, 2)),
    ("fluorine", "[F]", (1, 2, 3)),
    ("chlorine", "[Cl]", (1, 2, 3)),
    ("bromine_iodine", "[Br,I]", (1, 2)),
    ("alkene_cc", "[CX3]=[CX3]", (1, 2, 3, 4, 5)),
    ("enone", "[CX3]=[CX3][CX3]=O", (1, 2, 3)),
    ("pyranose_furanose", "[OX2;r5,r6][CX4;r5,r6]([OX2])[CX4;r5,r6]", (1, 2, 3, 4)),
)
_FG_PATTERNS: list[tuple[Chem.Mol, tuple[int, ...]]] | None = None


def _get_fg_patterns() -> list[tuple[Chem.Mol, tuple[int, ...]]]:
    global _FG_PATTERNS
    if _FG_PATTERNS is None:
        pats = []
        total = 0
        for name, smarts, thresh in _FG_SPECS:
            pat = Chem.MolFromSmarts(smarts)
            if pat is None:
                raise RuntimeError(f"Invalid SMARTS for {name}: {smarts}")
            pats.append((pat, thresh))
            total += len(thresh)
        assert total == 108, f"Expected 108 FG bits, got {total}"
        _FG_PATTERNS = pats
    return _FG_PATTERNS


# Exact count: 87 ring + 108 FG + 34 extra FG + 112 het-dist + 5 hybridization = 346 bits.
_EXTRA_FG_SPECS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("alkyne", "[CX2]#[CX2]", (1, 2)),
    ("conjugated_diene", "[CX3]=[CX3]-[CX3]=[CX3]", (1, 2)),
    ("quinone", "O=C1C=CC(=O)C=C1", (1,)),
    ("aromatic_n", "[n]", (1, 2, 3)),
    ("aromatic_o", "[o]", (1, 2)),
    ("aromatic_s", "[s]", (1, 2)),
    ("carbonyl_any", "[CX3]=[OX1]", (1, 2, 3, 4)),
    ("hydroxyl_any", "[OX2H]", (1, 2, 3, 4, 5)),
    ("methyl_group", "[CH3;!$([CH3]O)]", (1, 2, 3, 4, 5)),
    ("methylene_chain", "[CH2][CH2][CH2]", (1, 2, 3)),
    ("isopropyl_isobutyl", "[CH1]([CH3])[CH3]", (1, 2, 3)),
    ("tert_butyl_gem_dimethyl", "[C;X4;H0]([CH3])([CH3])", (1, 2)),
)
_EXTRA_FG_PATTERNS: list[tuple[Chem.Mol, tuple[int, ...]]] | None = None


def _get_extra_fg_patterns() -> list[tuple[Chem.Mol, tuple[int, ...]]]:
    global _EXTRA_FG_PATTERNS
    if _EXTRA_FG_PATTERNS is None:
        pats = []
        for name, smarts, thresh in _EXTRA_FG_SPECS:
            pat = Chem.MolFromSmarts(smarts)
            if pat is None:
                raise RuntimeError(f"Invalid SMARTS for {name}: {smarts}")
            pats.append((pat, thresh))
        _EXTRA_FG_PATTERNS = pats
    return _EXTRA_FG_PATTERNS


def _thermometer(val: int, thresholds: Sequence[int]) -> list[int]:
    return [1 if val >= t else 0 for t in thresholds]


def canonical_stereo_free_smiles(smiles: str) -> str | None:
    """Parse SMILES, strip stereochemistry, and return canonical SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def mol_from_smiles_stereo_free(smiles: str) -> Chem.Mol | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return mol


def compute_standard_4262(mol: Chem.Mol) -> np.ndarray:
    """Compute stereo-stripped 4,262-bit target (Morgan-4096 r=2 + MACCS-166) as uint8 (0/1)."""
    morgan = _MORGAN_R2_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8, copy=False)
    maccs_full = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)
    maccs = maccs_full[1:167]
    return np.concatenate([morgan, maccs], axis=0)


def compute_explicit_346_bits(mol: Chem.Mol) -> np.ndarray:
    """Compute 346 explicit ring-system, functional-group, and heteroatom-distance count bits."""
    bits: list[int] = []

    # 1. Ring-system count bits (87 bits)
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    bond_rings = ri.BondRings()
    n_rings = len(atom_rings)
    n_arom_rings = 0
    n_aliph_rings = 0
    n_sat_rings = 0
    n_carbo = 0
    n_hetero = 0
    size_counts = {3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0}
    for ar in atom_rings:
        sz = len(ar)
        size_counts[8 if sz >= 8 else sz] = size_counts.get(8 if sz >= 8 else sz, 0) + 1
        atoms = [mol.GetAtomWithIdx(i) for i in ar]
        is_arom = all(a.GetIsAromatic() for a in atoms)
        if is_arom:
            n_arom_rings += 1
        else:
            n_aliph_rings += 1
            if all(a.GetHybridization() == Chem.rdchem.HybridizationType.SP3 for a in atoms):
                n_sat_rings += 1
        if all(a.GetAtomicNum() == 6 for a in atoms):
            n_carbo += 1
        else:
            n_hetero += 1

    bits.extend(_thermometer(n_rings, (1, 2, 3, 4, 5, 6, 7, 8)))         # 8
    bits.extend(_thermometer(n_arom_rings, (1, 2, 3, 4, 5, 6)))         # 6
    bits.extend(_thermometer(n_aliph_rings, (1, 2, 3, 4, 5, 6)))        # 6
    bits.extend(_thermometer(n_sat_rings, (1, 2, 3, 4, 5)))             # 5
    bits.extend(_thermometer(n_carbo, (1, 2, 3, 4, 5, 6)))              # 6
    bits.extend(_thermometer(n_hetero, (1, 2, 3, 4, 5, 6)))             # 6
    bits.extend(_thermometer(size_counts[3], (1, 2, 3)))                # 3
    bits.extend(_thermometer(size_counts[4], (1, 2, 3)))                # 3
    bits.extend(_thermometer(size_counts[5], (1, 2, 3, 4, 5)))          # 5
    bits.extend(_thermometer(size_counts[6], (1, 2, 3, 4, 5, 6)))       # 6
    bits.extend(_thermometer(size_counts[7], (1, 2, 3)))                # 3
    bits.extend(_thermometer(size_counts[8], (1, 2, 3)))                # 3

    # Ring fusion, spiro, bridgehead, distinct ring systems (27 bits)
    bond_ring_membership: dict[int, int] = {}
    for br in bond_rings:
        for bidx in br:
            bond_ring_membership[bidx] = bond_ring_membership.get(bidx, 0) + 1
    n_fused_bonds = sum(1 for c in bond_ring_membership.values() if c >= 2)
    n_spiro = int(Chem.rdMolDescriptors.CalcNumSpiroAtoms(mol))
    n_bridgehead = int(Chem.rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
    # Connected components of rings sharing >=1 atom
    ring_sets = [set(ar) for ar in atom_rings]
    visited = [False] * len(ring_sets)
    n_systems = 0
    max_sys_size = 0
    for i in range(len(ring_sets)):
        if visited[i]:
            continue
        n_systems += 1
        stack = [i]
        visited[i] = True
        sz = 0
        while stack:
            cur = stack.pop()
            sz += 1
            for j in range(len(ring_sets)):
                if not visited[j] and (ring_sets[cur] & ring_sets[j]):
                    visited[j] = True
                    stack.append(j)
        if sz > max_sys_size:
            max_sys_size = sz

    bits.extend(_thermometer(n_fused_bonds, (1, 2, 3, 4, 5, 6, 7, 8)))  # 8
    bits.extend(_thermometer(n_spiro, (1, 2, 3)))                       # 3
    bits.extend(_thermometer(n_bridgehead, (1, 2, 3, 4, 5, 6)))         # 6
    bits.extend(_thermometer(max_sys_size, (2, 3, 4, 5, 6)))            # 5
    bits.extend(_thermometer(n_systems, (1, 2, 3, 4, 5)))               # 5
    assert len(bits) == 87

    # 2. Functional-group count bits (104 + 40 = 144 bits -> wait: check exact count)
    for pat, thresh in _get_fg_patterns():
        cnt = len(mol.GetSubstructMatches(pat))
        bits.extend(_thermometer(cnt, thresh))
    for pat, thresh in _get_extra_fg_patterns():
        cnt = len(mol.GetSubstructMatches(pat))
        bits.extend(_thermometer(cnt, thresh))
    # 87 + 104 + 38 = 229 bits so far!

    # 3. Heteroatom-distance count bits (8 pair types x 7 distances x 2 thresholds = 112 bits)
    dmat = Chem.GetDistanceMatrix(mol)
    atoms = list(mol.GetAtoms())
    idx_o = [a.GetIdx() for a in atoms if a.GetAtomicNum() == 8]
    idx_n = [a.GetIdx() for a in atoms if a.GetAtomicNum() == 7]
    idx_s = [a.GetIdx() for a in atoms if a.GetAtomicNum() == 16]
    idx_hal = [a.GetIdx() for a in atoms if a.GetAtomicNum() in (9, 17, 35, 53)]
    idx_arom_c = [a.GetIdx() for a in atoms if a.GetAtomicNum() == 6 and a.GetIsAromatic()]

    pair_groups = [
        (idx_o, idx_o, True),
        (idx_o, idx_n, False),
        (idx_n, idx_n, True),
        (idx_o, idx_s, False),
        (idx_n, idx_s, False),
        (idx_o, idx_hal, False),
        (idx_o, idx_arom_c, False),
        (idx_n, idx_arom_c, False),
    ]
    for g1, g2, sym in pair_groups:
        dist_counts = [0] * 7  # d = 1..7
        if g1 and g2:
            if sym:
                for ii in range(len(g1)):
                    a1 = g1[ii]
                    for jj in range(ii + 1, len(g1)):
                        d = int(round(dmat[a1, g1[jj]]))
                        if 1 <= d <= 7:
                            dist_counts[d - 1] += 1
            else:
                for a1 in g1:
                    for a2 in g2:
                        d = int(round(dmat[a1, a2]))
                        if 1 <= d <= 7:
                            dist_counts[d - 1] += 1
        for c in dist_counts:
            bits.append(1 if c >= 1 else 0)
            bits.append(1 if c >= 2 else 0)
    # 229 + 112 = 341 bits so far!

    # 4. Hybridization & branching bits (5 bits -> exact 346 bits)
    n_quat_c = sum(
        1 for a in atoms
        if a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.rdchem.HybridizationType.SP3 and a.GetTotalNumHs() == 0
    )
    n_tert_c = sum(
        1 for a in atoms
        if a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.rdchem.HybridizationType.SP3 and a.GetTotalNumHs() == 1
    )
    bits.extend(_thermometer(n_quat_c, (1, 2, 3)))  # 3
    bits.extend(_thermometer(n_tert_c, (2, 4)))     # 2

    out = np.asarray(bits, dtype=np.uint8)
    assert out.shape == (EXPLICIT_COUNT_BITS,), f"Expected {EXPLICIT_COUNT_BITS} bits, got {out.shape}"
    return out


def compute_augmented_6144(mol: Chem.Mol) -> np.ndarray:
    """Compute stereo-stripped 6,144-bit target as uint8 (0/1):
    [0:4262] standard (Morgan-4096 r=2 + MACCS-166)
    [4262:5286] Morgan-1024 r=3
    [5286:5798] TopologicalTorsion-512
    [5798:6144] Explicit 346 ring-system / functional-group / heteroatom-distance count bits.
    """
    std = compute_standard_4262(mol)
    r3 = _MORGAN_R3_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8, copy=False)
    tors = _TORSION_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8, copy=False)
    exp = compute_explicit_346_bits(mol)
    out = np.concatenate([std, r3, tors, exp], axis=0)
    assert out.shape == (AUGMENTED_BITS,)
    return out


def unpack_pack_4262(morgan_packed: np.ndarray, maccs_packed: np.ndarray) -> np.ndarray:
    """Unpack `w13_unified_timstof_pack` packed Morgan-4096 (N, 512) + MACCS-166 (N, 21) -> (N, 4262) uint8."""
    m = np.unpackbits(morgan_packed, axis=1, bitorder="big")[:, :MORGAN_R2_BITS]
    mc = np.unpackbits(maccs_packed, axis=1, bitorder="big")[:, :MACCS_BITS]
    return np.concatenate([m, mc], axis=1)
