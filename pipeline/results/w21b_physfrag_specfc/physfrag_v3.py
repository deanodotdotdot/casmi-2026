"""PhysFrag-v3: Zero-Training, Stereo-Invariant, Pure-RDKit Physical Fragmentation Matcher.

Designed for Wave 21B (`w21b-physfrag-specfc`) on top of the `0.501` (`LSE + FIORA v2`) stack.
Upgrades over `pipeline/isomer_rank/fragments.py` (`frag2` / `rules_v2`):
  1. Continuous exact-mass Gaussian ppm matching (`sigma_ppm = 7.0`, cutoff `20.0 ppm`) with
     Stein-Scott mass-intensity weighting (`sqrt(intensity) * sqrt(mz)`), up to top 48 peaks
     above 1% floor below `precursor_mz - 1.5 Da`.
  2. Explicit bond-depth / dissociation-energy hierarchy:
       - Depth 1: 1-bond acyclic cleavages (heteroatom/labile 1.00, C-C 0.88)
       - Depth 2a: 2-bond ring openings / Retro-Diels-Alder, INCLUDING heterocyclic aromatic
         rings (flavone/flavonol pyrone C-ring, coumarin, chromone, alkaloid rings that `frag2`
         skips!) while excluding pure carbocyclic benzene rings (hetero/RDA 0.85, alicyclic 0.72)
       - Depth 2b: 2-bond acyclic cleavages (0.60 / 0.48 / 0.38 by labile-bond count)
       - Depth 3: Glycosidic / labile-ester / amide cascade (deglycosylated/core 1-bond &
         2-bond ring openings, 0.45)
  3. Broader H-shift window (`dH in {-2, -1, 0, +1, +2}`, weighted `{0: 1.00, 1: 0.90, 2: 0.50}`)
     + explicit functional-group-gated heteroatom/NP neutral-loss cascades
     (`H2O, 2*H2O, CO, CO2, NH3, CH3OH, C2H2O, HCOOH, SO3, H3PO4, Pentose, Deoxyhexose,
     Hexose, Glucuronide`) on BOTH precursor AND 1-bond fragments (each 1-bond fragment only
     emits losses whose functional group AND elemental atoms live on that fragment!).
  4. Two orthogonal zero-training physical sub-scores (plus analytical background-excess &
     contrastive LLR diagnostics):
       - `explained_intensity_weighted`: Stein-Scott mass-weighted fraction of MS2 signal
         explained with Gaussian ppm + depth + H-shift quality.
       - `specificity_coverage`: penalizes floppy molecules generating thousands of fragment
         masses that hit peaks by chance (log-complexity penalty, analytical random-mass
         background excess `exp_w - p_bg`, and ion hit-rate precision).
  5. Supports all 10 singly-charged monomer adducts (`[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`,
     `[M+K]+`, `[M-H2O+H]+`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-2H2O+H]+`, `[M-H2O-H]-`).
  6. Strictly stereo-invariant (`P3 stereo == 0.0` via `Chem.RemoveStereochemistry` + canonical
     SMILES) and 100% pure RDKit + NumPy (`MASS_SPEC_DISABLE_FAST_CHEM=1` compatible).
"""
from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import get_context
from typing import Sequence

import numpy as np

from clean.adducts import ADDUCTS, H2O, HCOOH, K, NA, PROTON, norm_adduct

# Exact monoisotopic atomic/neutral masses (Da)
H_ATOM = 1.00782503207
MIN_HEAVY = 2
PAIR_MAX_HEAVY = 90
FLOOR = 0.01
MAX_PEAKS = 48
BELOW_PRECURSOR = 1.5

# Continuous Gaussian ppm matching parameters (fixed physics constants, zero training)
SIGMA_PPM = 7.0
CUTOFF_PPM = 20.0
_INV_2SIGMA2 = 0.5 / (SIGMA_PPM * SIGMA_PPM)
_SQRT_2PI = float(np.sqrt(2.0 * np.pi))

# Broader H-shift window for bond-cut fragments vs neutral-loss fragments
FRAG_SHIFTS = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
FRAG_SHIFT_W = np.array([0.50, 0.90, 1.00, 0.90, 0.50], dtype=np.float64)

NL_FRAG_SHIFTS = np.array([-1, 0, 1], dtype=np.int64)
NL_FRAG_SHIFT_W = np.array([0.85, 1.00, 0.85], dtype=np.float64)

NL_PREC_SHIFTS = np.array([-1, 0, 1], dtype=np.int64)
NL_PREC_SHIFT_W = np.array([0.45, 1.00, 0.45], dtype=np.float64)

# Bond-depth / dissociation-energy weights (fixed textbook BDE ordering)
W_DEPTH1_LABILE = 1.00   # 1-bond acyclic C-O, C-N, C-S, C-P, etc.
W_DEPTH1_CC = 0.88       # 1-bond acyclic C-C
W_DEPTH2_RDA = 0.85      # 2-bond heterocyclic ring opening / Retro-Diels-Alder
W_DEPTH2_RING = 0.72     # 2-bond alicyclic ring opening
W_DEPTH2_AC_LL = 0.60    # 2-bond acyclic (both labile)
W_DEPTH2_AC_LC = 0.48    # 2-bond acyclic (1 labile + 1 C-C)
W_DEPTH2_AC_CC = 0.38    # 2-bond acyclic (both C-C)
W_DEPTH3_CASC = 0.45     # 3-bond glycosidic / labile-ester cascade
W_NL_PREC = 0.85         # precursor explicit neutral loss
W_NL_PREC_2STEP = 0.55   # precursor 2-step neutral loss (e.g., sugar + H2O, CO2 + H2O)
W_NL_FRAG1 = 0.55        # 1-bond fragment explicit neutral loss

# Explicit heteroatom / NP neutral-loss table:
# (name, exact_mass_da, req_group_bit, (minC, minH, minO, minN, minS, minP), weight_mult)
# Group bit indices:
GRP_OH = 0        # aliphatic/phenolic OH or COOH
GRP_COOH = 1      # COOH / ester / lactone / carbonate (CO2, HCOOH)
GRP_CARBONYL = 2  # ketone / aldehyde / ester / amide / phenol / ether (CO)
GRP_AMINE = 3     # NH2 / NH / amide / guanidine (NH3)
GRP_METHOXY = 4   # O-CH3 / methyl ester (CH3OH)
GRP_ACETYL = 5    # CH3-C(=O)-O/N (C2H2O)
GRP_SULFATE = 6   # sulfate / sulfonate (SO3)
GRP_PHOSPHATE = 7 # phosphate / phosphonate (H3PO4)
GRP_PENTOSE = 8
GRP_DEOXYHEX = 9
GRP_HEXOSE = 10
GRP_GLUCURON = 11
N_GROUPS = 12

SMARTS_V3: dict[int, str] = {
    GRP_OH: "[OX2H1]",
    GRP_COOH: "[CX3](=O)[OX2H1,OX1-,OX2]",
    GRP_CARBONYL: "[$([#6X3]=O),$([OX2H1]c),$([oX2])]",
    GRP_AMINE: "[$([NX3;H2,H1]),$([NX4+;H3,H2])]",
    GRP_METHOXY: "[CH3][OX2][#6]",
    GRP_ACETYL: "[CH3][CX3](=O)[OX2,NX3]",
    GRP_SULFATE: "[SX4](=O)(=O)[OX2,OX1-]",
    GRP_PHOSPHATE: "[PX4](=O)([OX2,OX1-])[OX2,OX1-]",
}

SUGAR_RESIDUES: tuple[tuple[str, int, float], ...] = (
    ("Pentose", GRP_PENTOSE, 132.042258736),
    ("Deoxyhexose", GRP_DEOXYHEX, 146.057908800),
    ("Hexose", GRP_HEXOSE, 162.052823420),
    ("Glucuronide", GRP_GLUCURON, 176.032087976),
)

# (name, mass, grp_bit, min_atoms(C,H,O,N,S,P), rel_weight, allow_on_frag1)
NEUTRAL_LOSSES: tuple[tuple[str, float, int, tuple[int, int, int, int, int, int], float, bool], ...] = (
    ("H2O", 18.010564684, GRP_OH, (0, 2, 1, 0, 0, 0), 1.00, True),
    ("2*H2O", 36.021129368, GRP_OH, (0, 4, 2, 0, 0, 0), 0.75, True),
    ("CO", 27.994914620, GRP_CARBONYL, (1, 0, 1, 0, 0, 0), 0.90, True),
    ("CO2", 43.989829240, GRP_COOH, (1, 0, 2, 0, 0, 0), 0.95, True),
    ("NH3", 17.026549101, GRP_AMINE, (0, 3, 0, 1, 0, 0), 0.90, True),
    ("CH3OH", 32.026214748, GRP_METHOXY, (1, 4, 1, 0, 0, 0), 0.90, True),
    ("C2H2O", 42.010564684, GRP_ACETYL, (2, 2, 1, 0, 0, 0), 0.95, True),
    ("HCOOH", 46.005479304, GRP_COOH, (1, 2, 2, 0, 0, 0), 0.85, True),
    ("SO3", 79.956814860, GRP_SULFATE, (0, 0, 3, 0, 1, 0), 1.00, True),
    ("H3PO4", 97.976895580, GRP_PHOSPHATE, (0, 3, 4, 0, 0, 1), 1.00, True),
    ("Pentose", 132.042258736, GRP_PENTOSE, (5, 8, 4, 0, 0, 0), 1.00, True),
    ("Deoxyhexose", 146.057908800, GRP_DEOXYHEX, (6, 10, 4, 0, 0, 0), 1.00, True),
    ("Hexose", 162.052823420, GRP_HEXOSE, (6, 10, 5, 0, 0, 0), 1.00, True),
    ("Glucuronide", 176.032087976, GRP_GLUCURON, (6, 8, 6, 0, 0, 0), 1.00, True),
)

# 2-step precursor neutral-loss combinations (e.g. glycoside losing sugar + H2O, acid losing CO2 + H2O)
PRECURSOR_2STEP_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 2),   # H2O + CO
    (0, 3),   # H2O + CO2
    (0, 4),   # H2O + NH3
    (0, 5),   # H2O + CH3OH
    (0, 6),   # H2O + C2H2O
    (0, 7),   # H2O + HCOOH
    (0, 10),  # H2O + Pentose
    (0, 11),  # H2O + Deoxyhexose
    (0, 12),  # H2O + Hexose
    (0, 13),  # H2O + Glucuronide
    (2, 3),   # CO + CO2
    (2, 5),   # CO + CH3OH
    (10, 12), # Pentose + Hexose
    (11, 12), # Deoxyhexose + Hexose (rutinose!)
    (12, 12), # 2*Hexose (disaccharide!)
    (12, 13), # Hexose + Glucuronide
)

_PT = None
_PATS_V3 = None


def _get_pt():
    global _PT
    if _PT is None:
        from rdkit import Chem
        _PT = Chem.GetPeriodicTable()
    return _PT


def _get_pats():
    global _PATS_V3
    if _PATS_V3 is None:
        from rdkit import Chem
        _PATS_V3 = {k: Chem.MolFromSmarts(v) for k, v in SMARTS_V3.items()}
    return _PATS_V3


def _atom_mass(atom) -> float:
    pt = _get_pt()
    z, iso = atom.GetAtomicNum(), atom.GetIsotope()
    m = pt.GetMassForIsotope(z, iso) if iso else pt.GetMostCommonIsotopeMass(z)
    return float(m + atom.GetTotalNumHs() * H_ATOM)


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _components(n: int, edges: Sequence[tuple[int, int]], skip: set[int]) -> list[int]:
    parent = list(range(n))
    for e, (a, b) in enumerate(edges):
        if e in skip:
            continue
        ra, rb = _find(parent, a), _find(parent, b)
        if ra != rb:
            parent[ra] = rb
    return [_find(parent, i) for i in range(n)]


def canonical_stereo_free_smiles(smiles: str) -> str | None:
    """Canonical stereo-free SMILES (guarantees exact `P3 stereo == 0.0` and atom-order invariance)."""
    if not isinstance(smiles, str) or not smiles:
        return None
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    Chem.RemoveStereochemistry(mol)
    # Preserves explicit isotopes (if any) while stripping all @/@@ and E/Z stereochemistry
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def _detect_sugars_and_bonds(mol, edges: list[tuple[int, int]], atom_masses: np.ndarray):
    """Detect terminal AND inner glycosidic sugar residues, returning:
      - sugar_atom_bits: (n_atoms,) int64 bitmask marking atoms belonging to each detected sugar residue
      - sugar_counts: dict[int, int] of GRP_* -> count
      - glycosidic_bonds: set[int] of exocyclic anomeric bond indices for depth-3 deglycosylation cascades
    """
    n = mol.GetNumAtoms()
    sugar_atom_bits = np.zeros(n, dtype=np.int64)
    sugar_counts = {bit: 0 for _, bit, _ in SUGAR_RESIDUES}
    glycosidic_bonds: set[int] = set()

    sugar_rings: list[tuple[tuple[int, ...], set[int], int]] = []
    sugar_anomer_idxs: set[int] = set()
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        ox = [a for a in atoms if a.GetAtomicNum() == 8]
        if len(ox) != 1 or any(a.GetAtomicNum() not in (6, 8) or a.GetIsAromatic() for a in atoms):
            continue
        if any(a.GetAtomicNum() == 6 and a.GetHybridization().name != "SP3" for a in atoms):
            continue
        rset = set(ring)
        ox_idx = ox[0].GetIdx()
        sugar_rings.append((ring, rset, ox_idx))
        for nb in ox[0].GetNeighbors():
            if nb.GetIdx() in rset and nb.GetAtomicNum() == 6:
                if any(
                    b.GetOtherAtom(nb).GetIdx() not in rset
                    and b.GetOtherAtom(nb).GetAtomicNum() in (7, 8)
                    and b.GetBondTypeAsDouble() == 1.0
                    for b in nb.GetBonds()
                ):
                    sugar_anomer_idxs.add(nb.GetIdx())

    seen: set[tuple[int, int]] = set()
    for ring, rset, ox_idx in sugar_rings:
        ox_atom = mol.GetAtomWithIdx(ox_idx)
        matched_ring = False
        has_anomeric = False
        for anomer in ox_atom.GetNeighbors():
            if anomer.GetIdx() not in rset:
                continue
            for b in anomer.GetBonds():
                x = b.GetOtherAtom(anomer)
                if x.GetIdx() in rset or x.GetAtomicNum() not in (7, 8) or b.GetBondTypeAsDouble() != 1.0:
                    continue
                if not any(y.GetIdx() != anomer.GetIdx() and y.GetAtomicNum() > 1 for y in x.GetNeighbors()):
                    continue
                has_anomeric = True
                glycosidic_bonds.add(b.GetIdx())
                if (anomer.GetIdx(), x.GetIdx()) in seen:
                    continue
                seen.add((anomer.GetIdx(), x.GetIdx()))
                comp = _components(n, edges, {b.GetIdx()})
                side = [i for i in range(n) if comp[i] == comp[anomer.GetIdx()]]
                m = float(atom_masses[side].sum()) - H_ATOM
                for _, bit, ref in SUGAR_RESIDUES:
                    if abs(m - ref) < 0.006:
                        sugar_counts[bit] += 1
                        sugar_atom_bits[side] |= (1 << bit)
                        matched_ring = True
                        break
        if has_anomeric and not matched_ring:
            other_anomers = sugar_anomer_idxs - rset
            cut_bonds: set[int] = set()
            for idx_a in ring:
                atom = mol.GetAtomWithIdx(idx_a)
                is_anomer_c = any(nb.GetIdx() == ox_idx for nb in atom.GetNeighbors())
                for b in atom.GetBonds():
                    x = b.GetOtherAtom(atom)
                    if x.GetIdx() in rset or b.GetBondTypeAsDouble() != 1.0:
                        continue
                    if x.GetAtomicNum() in (7, 8) and any(y.GetIdx() != idx_a and y.GetAtomicNum() > 1 for y in x.GetNeighbors()):
                        if is_anomer_c:
                            cut_bonds.add(b.GetIdx())
                        else:
                            for b2 in x.GetBonds():
                                z = b2.GetOtherAtom(x)
                                if b2.GetIdx() != b.GetIdx() and b2.GetBondTypeAsDouble() == 1.0 and z.GetIdx() in other_anomers:
                                    cut_bonds.add(b2.GetIdx())
                    elif x.GetAtomicNum() == 6:
                        for b2 in x.GetBonds():
                            y = b2.GetOtherAtom(x)
                            if y.GetIdx() == idx_a or b2.GetBondTypeAsDouble() != 1.0 or y.GetAtomicNum() != 8:
                                continue
                            for b3 in y.GetBonds():
                                z = b3.GetOtherAtom(y)
                                if z.GetIdx() != x.GetIdx() and b3.GetBondTypeAsDouble() == 1.0 and z.GetIdx() in other_anomers:
                                    cut_bonds.add(b3.GetIdx())
            if len(cut_bonds) >= 2:
                comp = _components(n, edges, cut_bonds)
                side = [i for i in range(n) if comp[i] == comp[ox_idx]]
                anomer_idxs = {nb.GetIdx() for nb in ox_atom.GetNeighbors() if nb.GetIdx() in rset}
                n_anomer_cut = sum(
                    1 for e_i in cut_bonds
                    if edges[e_i][0] in anomer_idxs or edges[e_i][1] in anomer_idxs
                )
                n_other_cut = len(cut_bonds) - n_anomer_cut
                m = float(atom_masses[side].sum()) + (n_other_cut - n_anomer_cut) * H_ATOM
                for _, bit, ref in SUGAR_RESIDUES:
                    if abs(m - ref) < 0.006:
                        sugar_counts[bit] += 1
                        sugar_atom_bits[side] |= (1 << bit)
                        glycosidic_bonds.update(cut_bonds)
                        break

    return sugar_atom_bits, sugar_counts, glycosidic_bonds


@dataclass(slots=True)
class PhysFragStructure:
    """Compact physical fragment table of one stereo-free candidate structure."""
    can_smiles: str
    neutral_mass: float
    n_heavy: int
    # Bond-cut fragments (expanded with FRAG_SHIFTS = -2..+2 at matching time)
    frag_mass: np.ndarray     # float64 sorted unique (to 1e-5 Da)
    frag_weight: np.ndarray   # float64 max depth weight per unique mass
    # Explicit 1-bond fragment neutral losses (expanded with NL_FRAG_SHIFTS = -1..+1)
    nl_frag_mass: np.ndarray
    nl_frag_weight: np.ndarray
    # Explicit precursor neutral losses (expanded with NL_PREC_SHIFTS = -1..+1; excl. intact M)
    nl_prec_mass: np.ndarray
    nl_prec_weight: np.ndarray
    # Water-depleted precursor losses (M - H2O - L) for [M-H2O+H]+ / [M-H2O-H]-
    nl_prec_h2o_mass: np.ndarray
    nl_prec_h2o_weight: np.ndarray


def _dedup_mass_weight(masses: list[np.ndarray], weights: list[np.ndarray], min_mass: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    if not masses:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    m = np.concatenate(masses)
    w = np.concatenate(weights)
    ok = np.isfinite(m) & (m >= min_mass) & (w > 0.0)
    if not ok.any():
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    m, w = m[ok], w[ok]
    key = np.round(m * 1e5).astype(np.int64)
    # Sort by key ascending, weight descending so first occurrence of each key holds max weight
    order = np.lexsort((-w, key))
    key, m, w = key[order], m[order], w[order]
    first = np.r_[True, key[1:] != key[:-1]]
    return m[first].astype(np.float64), w[first].astype(np.float64)


def _ring_openings(
    mol,
    n: int,
    edges: list[tuple[int, int]],
    mass: np.ndarray,
    heavy: np.ndarray,
    base_skip: set[int],
    w_scale: float,
    out_m: list[np.ndarray],
    out_w: list[np.ndarray],
    allowed_atoms: set[int] | None = None,
) -> None:
    """2-bond ring openings & heterocyclic aromatic Retro-Diels-Alder cleavages."""
    from rdkit import Chem

    comp0 = _components(n, edges, base_skip)
    n_comp0 = len(set(comp0))
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    bond_rings = ri.BondRings()
    done: set[tuple[int, int]] = set()

    for aring, bring in zip(atom_rings, bond_rings):
        rlen = len(aring)
        if rlen > 12:
            continue
        if allowed_atoms is not None and not all(a in allowed_atoms for a in aring):
            continue
        ring_atoms = [mol.GetAtomWithIdx(a) for a in aring]
        has_hetero = any(a.GetAtomicNum() in (7, 8, 16) for a in ring_atoms)
        all_arom = all(a.GetIsAromatic() for a in ring_atoms)

        # Skip pure carbocyclic aromatic rings (benzene, naphthalene rings) — extremely high BDE!
        if all_arom and not has_hetero:
            continue

        cut_bonds: list[int] = []
        has_double_nonarom = False
        for e in bring:
            if e in base_skip:
                continue
            b = mol.GetBondWithIdx(e)
            bt = b.GetBondType()
            if bt == Chem.BondType.DOUBLE and not b.GetIsAromatic():
                has_double_nonarom = True
            if all_arom:
                # Heterocyclic aromatic ring (e.g. flavone pyrone C-ring, coumarin, indole, furan):
                # allow ring bonds in 5- or 6-membered hetero-rings to cleave for RDA!
                if rlen in (5, 6):
                    cut_bonds.append(e)
            else:
                if bt == Chem.BondType.SINGLE and not b.GetIsAromatic():
                    cut_bonds.append(e)

        if len(cut_bonds) < 2:
            continue
        cut_bonds.sort()
        w_ring = (W_DEPTH2_RDA if (has_hetero or (rlen == 6 and has_double_nonarom)) else W_DEPTH2_RING) * w_scale

        for x in range(len(cut_bonds)):
            for y in range(x + 1, len(cut_bonds)):
                pair = (cut_bonds[x], cut_bonds[y])
                if pair in done:
                    continue
                done.add(pair)
                skip = base_skip | {pair[0], pair[1]}
                comp = _components(n, edges, skip)
                if len(set(comp)) <= n_comp0:
                    continue
                lab = np.unique(comp, return_inverse=True)[1]
                cm = np.bincount(lab, weights=mass)
                ch = np.bincount(lab, weights=heavy).astype(np.int64)
                if allowed_atoms is not None:
                    # Keep only newly split components that live inside allowed_atoms
                    in_mask = np.zeros(n, dtype=np.int64)
                    for ai in allowed_atoms:
                        in_mask[ai] = 1
                    c_in = np.bincount(lab, weights=in_mask).astype(np.int64)
                    c_tot = np.bincount(lab).astype(np.int64)
                    ok = (ch >= MIN_HEAVY) & (c_in == c_tot) & (c_tot < len(allowed_atoms))
                else:
                    ok = ch >= MIN_HEAVY
                if ok.any():
                    out_m.append(cm[ok])
                    out_w.append(np.full(int(ok.sum()), w_ring, dtype=np.float64))


def structure_v3(smiles: str) -> PhysFragStructure | None:
    """Compute stereo-free `PhysFragStructure` for one SMILES using pure RDKit + NumPy."""
    can_smi = canonical_stereo_free_smiles(smiles)
    if can_smi is None:
        return None
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(can_smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    atoms = list(mol.GetAtoms())
    n = len(atoms)
    mass = np.array([_atom_mass(a) for a in atoms], dtype=np.float64)
    z_arr = np.array([a.GetAtomicNum() for a in atoms], dtype=np.int64)
    h_arr = np.array([a.GetTotalNumHs() for a in atoms], dtype=np.int64)
    heavy = (z_arr > 1).astype(np.int64)
    n_heavy = int(heavy.sum())
    tot_mass = float(mass.sum())

    # Elemental count matrix per atom: (n, 6) for (C, H, O, N, S, P)
    elem = np.zeros((n, 6), dtype=np.int64)
    elem[:, 0] = (z_arr == 6)
    elem[:, 1] = h_arr + (z_arr == 1)
    elem[:, 2] = (z_arr == 8)
    elem[:, 3] = (z_arr == 7)
    elem[:, 4] = (z_arr == 16)
    elem[:, 5] = (z_arr == 15)

    edges: list[tuple[int, int]] = []
    bridge: list[int] = []
    bridge_labile: list[bool] = []
    for b in mol.GetBonds():
        e = len(edges)
        a_i, b_i = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges.append((a_i, b_i))
        cuttable = b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()
        if cuttable and not b.IsInRing():
            bridge.append(e)
            is_lab = (z_arr[a_i] != 6) or (z_arr[b_i] != 6)
            bridge_labile.append(bool(is_lab))

    # Functional-group bitmask per atom (for exact precursor AND 1-bond fragment neutral-loss gating!)
    pats = _get_pats()
    grp_bits = np.zeros(n, dtype=np.int64)
    grp_counts = np.zeros(N_GROUPS, dtype=np.int64)
    for bit, pat in pats.items():
        if pat is None:
            continue
        matches = mol.GetSubstructMatches(pat)
        grp_counts[bit] = len(matches)
        for m_tup in matches:
            for ai in m_tup:
                grp_bits[ai] |= (1 << bit)

    sugar_bits, sugar_cnt, glyc_bonds = _detect_sugars_and_bonds(mol, edges, mass)
    grp_bits |= sugar_bits
    for bit, cnt in sugar_cnt.items():
        grp_counts[bit] = cnt

    out_m: list[np.ndarray] = []
    out_w: list[np.ndarray] = []
    nl_f1_m: list[np.ndarray] = []
    nl_f1_w: list[np.ndarray] = []

    pairs_ok = n_heavy <= PAIR_MAX_HEAVY

    # ------------------------------------------------------------------
    # Depth 1 & Depth 2b: Acyclic bridge-tree cuts + 1-bond fragment neutral-loss cascades
    # ------------------------------------------------------------------
    if bridge:
        b_lab = np.array(bridge_labile, dtype=bool)
        node = np.unique(_components(n, edges, set(bridge)), return_inverse=True)[1]
        n_node = int(node.max()) + 1
        node_m = np.bincount(node, weights=mass, minlength=n_node)
        node_h = np.bincount(node, weights=heavy, minlength=n_node).astype(np.int64)
        node_el = np.zeros((n_node, 6), dtype=np.int64)
        for col in range(6):
            node_el[:, col] = np.bincount(node, weights=elem[:, col], minlength=n_node).astype(np.int64)
        # Per-node functional group counts (for each of the 12 bits, count of atoms carrying that bit)
        node_gcnt = np.zeros((n_node, N_GROUPS), dtype=np.int64)
        for bit in range(N_GROUPS):
            has_b = ((grp_bits >> bit) & 1).astype(np.int64)
            if has_b.any():
                node_gcnt[:, bit] = np.bincount(node, weights=has_b, minlength=n_node).astype(np.int64)

        adj: list[list[tuple[int, int]]] = [[] for _ in range(n_node)]
        for j, e in enumerate(bridge):
            a, b = int(node[edges[e][0]]), int(node[edges[e][1]])
            adj[a].append((b, j))
            adj[b].append((a, j))

        child = np.zeros(len(bridge), dtype=np.int64)
        tree = np.full(n_node, -1, dtype=np.int64)
        tin = np.zeros(n_node, dtype=np.int64)
        tout = np.zeros(n_node, dtype=np.int64)
        sub_m = node_m.copy()
        sub_h = node_h.copy()
        sub_el = node_el.copy()
        sub_gcnt = node_gcnt.copy()
        clock = 0
        for root in range(n_node):
            if tree[root] >= 0:
                continue
            tree[root] = root
            stack, order = [(root, -1, 0)], []
            while stack:
                v, pe, state = stack.pop()
                if state == 0:
                    tin[v] = clock
                    clock += 1
                    order.append(v)
                    stack.append((v, pe, 1))
                    for w_n, j in adj[v]:
                        if j != pe and tree[w_n] < 0:
                            tree[w_n] = root
                            child[j] = w_n
                            stack.append((w_n, j, 0))
                else:
                    tout[v] = clock
            for v in reversed(order):
                for w_n, j in adj[v]:
                    if child[j] == w_n and tin[w_n] > tin[v]:
                        sub_m[v] += sub_m[w_n]
                        sub_h[v] += sub_h[w_n]
                        sub_el[v] += sub_el[w_n]
                        sub_gcnt[v] += sub_gcnt[w_n]

        tot_m_t = np.bincount(tree, weights=node_m, minlength=n_node)
        tot_h_t = np.bincount(tree, weights=node_h, minlength=n_node).astype(np.int64)
        tot_el_t = np.zeros((n_node, 6), dtype=np.int64)
        for col in range(6):
            tot_el_t[:, col] = np.bincount(tree, weights=node_el[:, col], minlength=n_node).astype(np.int64)
        tot_gcnt_t = np.zeros((n_node, N_GROUPS), dtype=np.int64)
        for bit in range(N_GROUPS):
            tot_gcnt_t[:, bit] = np.bincount(tree, weights=node_gcnt[:, bit], minlength=n_node).astype(np.int64)

        c = child
        tr_c = tree[c]
        w_d1 = np.where(b_lab, W_DEPTH1_LABILE, W_DEPTH1_CC)

        # Both sides of every 1-bond acyclic cut
        side1_m, side1_h = sub_m[c], sub_h[c]
        side2_m, side2_h = tot_m_t[tr_c] - side1_m, tot_h_t[tr_c] - side1_h
        side1_el, side2_el = sub_el[c], tot_el_t[tr_c] - sub_el[c]
        side1_g, side2_g = sub_gcnt[c], tot_gcnt_t[tr_c] - sub_gcnt[c]

        ok1 = side1_h >= MIN_HEAVY
        ok2 = side2_h >= MIN_HEAVY
        if ok1.any():
            out_m.append(side1_m[ok1])
            out_w.append(w_d1[ok1])
        if ok2.any():
            out_m.append(side2_m[ok2])
            out_w.append(w_d1[ok2])

        # Explicit neutral-loss cascades on 1-bond fragments (strictly gated by fragment's own groups & atoms!)
        f1_m = np.concatenate([side1_m[ok1], side2_m[ok2]]) if (ok1.any() or ok2.any()) else np.zeros(0)
        if len(f1_m) > 0:
            f1_w = np.concatenate([w_d1[ok1], w_d1[ok2]])
            f1_el = np.vstack([side1_el[ok1], side2_el[ok2]])
            f1_g = np.vstack([side1_g[ok1], side2_g[ok2]])
            for _lname, lmass, lbit, min_at, lrel, allow_f1 in NEUTRAL_LOSSES:
                if not allow_f1:
                    continue
                can = (f1_g[:, lbit] > 0) & (f1_m - lmass >= 24.0)
                if not can.any():
                    continue
                for col, req in enumerate(min_at):
                    if req > 0:
                        can &= (f1_el[:, col] >= req)
                if can.any():
                    nl_f1_m.append(f1_m[can] - lmass)
                    nl_f1_w.append(f1_w[can] * (W_NL_FRAG1 * lrel))

        # Depth 2b: 2-bond acyclic cuts
        if pairs_ok and len(bridge) > 1:
            ii, jj = np.triu_indices(len(bridge), 1)
            ci, cj = c[ii], c[jj]
            same = tree[ci] == tree[cj]
            ii, jj, ci, cj = ii[same], jj[same], ci[same], cj[same]
            if len(ii) > 0:
                n_lab = b_lab[ii].astype(np.int8) + b_lab[jj].astype(np.int8)
                w_d2 = np.where(n_lab == 2, W_DEPTH2_AC_LL, np.where(n_lab == 1, W_DEPTH2_AC_LC, W_DEPTH2_AC_CC))
                Tm = tot_m_t[tree[ci]]
                Th = tot_h_t[tree[ci]]
                j_under_i = (tin[ci] <= tin[cj]) & (tin[cj] < tout[ci])
                i_under_j = (tin[cj] <= tin[ci]) & (tin[ci] < tout[cj])
                nested = j_under_i | i_under_j
                inner = np.where(j_under_i, cj, ci)
                outer = np.where(j_under_i, ci, cj)

                p1_m = np.where(nested, sub_m[inner], sub_m[ci])
                p1_h = np.where(nested, sub_h[inner], sub_h[ci])
                p2_m = np.where(nested, sub_m[outer] - sub_m[inner], sub_m[cj])
                p2_h = np.where(nested, sub_h[outer] - sub_h[inner], sub_h[cj])
                p3_m = np.where(nested, Tm - sub_m[outer], Tm - sub_m[ci] - sub_m[cj])
                p3_h = np.where(nested, Th - sub_h[outer], Th - sub_h[ci] - sub_h[cj])
                for pm, ph in ((p1_m, p1_h), (p2_m, p2_h), (p3_m, p3_h)):
                    okp = ph >= MIN_HEAVY
                    if okp.any():
                        out_m.append(pm[okp])
                        out_w.append(w_d2[okp])

    # ------------------------------------------------------------------
    # Depth 2a: 2-bond ring openings & heterocyclic aromatic RDA
    # ------------------------------------------------------------------
    if pairs_ok:
        _ring_openings(mol, n, edges, mass, heavy, set(), 1.0, out_m, out_w, allowed_atoms=None)

    # ------------------------------------------------------------------
    # Depth 3: Glycosidic cascade (strip all glycosidic bonds -> ring openings & 1-bond cuts on core)
    # ------------------------------------------------------------------
    if pairs_ok and glyc_bonds:
        comp_dg = _components(n, edges, glyc_bonds)
        # Identify the aglycone / core component(s) that are NOT purely sugar atoms and have >= 5 heavy atoms
        by_c: dict[int, list[int]] = {}
        for ai, cid in enumerate(comp_dg):
            by_c.setdefault(cid, []).append(ai)
        for cid, a_list in by_c.items():
            if int(heavy[a_list].sum()) < 5:
                continue
            if all(sugar_bits[ai] != 0 for ai in a_list):
                continue
            # Also add the deglycosylated aglycone core itself if >= 2 glycosidic bonds were cut!
            if len(glyc_bonds) >= 2:
                out_m.append(np.array([float(mass[a_list].sum())], dtype=np.float64))
                out_w.append(np.array([W_DEPTH2_AC_LL], dtype=np.float64))
            aset = set(a_list)
            # Depth 3 ring openings inside the deglycosylated aglycone core (captures flavone glycoside RDA!)
            _ring_openings(mol, n, edges, mass, heavy, glyc_bonds, W_DEPTH3_CASC / W_DEPTH2_RDA, out_m, out_w, allowed_atoms=aset)
            # Depth 3 1-bond acyclic cuts inside the aglycone core
            for e in bridge:
                if e in glyc_bonds:
                    continue
                ea, eb = edges[e]
                if ea in aset and eb in aset:
                    comp_sub = _components(n, edges, glyc_bonds | {e})
                    s_a = [ai for ai in a_list if comp_sub[ai] == comp_sub[ea]]
                    s_b = [ai for ai in a_list if comp_sub[ai] == comp_sub[eb]]
                    if int(heavy[s_a].sum()) >= MIN_HEAVY:
                        out_m.append(np.array([float(mass[s_a].sum())], dtype=np.float64))
                        out_w.append(np.array([W_DEPTH3_CASC], dtype=np.float64))
                    if int(heavy[s_b].sum()) >= MIN_HEAVY:
                        out_m.append(np.array([float(mass[s_b].sum())], dtype=np.float64))
                        out_w.append(np.array([W_DEPTH3_CASC], dtype=np.float64))

    # ------------------------------------------------------------------
    # Explicit Precursor Neutral-Loss Cascades (1-step & 2-step)
    # ------------------------------------------------------------------
    tot_el = elem.sum(axis=0)
    prec_nl_m: list[np.ndarray] = []
    prec_nl_w: list[np.ndarray] = []
    prec_h2o_m: list[np.ndarray] = []
    prec_h2o_w: list[np.ndarray] = []

    can_loss = np.zeros(len(NEUTRAL_LOSSES), dtype=bool)
    for idx_l, (_lname, lmass, lbit, min_at, lrel, _) in enumerate(NEUTRAL_LOSSES):
        if grp_counts[lbit] <= 0 or tot_mass - lmass < 24.0:
            continue
        ok_el = True
        for col, req in enumerate(min_at):
            if req > 0 and tot_el[col] < req:
                ok_el = False
                break
        if not ok_el:
            continue
        # Special guard: 2*H2O requires at least 2 O atoms and at least 1 OH (or >=2 OH/COOH)
        if idx_l == 1 and tot_el[2] < 2:
            continue
        can_loss[idx_l] = True
        prec_nl_m.append(np.array([tot_mass - lmass], dtype=np.float64))
        prec_nl_w.append(np.array([W_NL_PREC * lrel], dtype=np.float64))
        # Also water-depleted precursor loss (M - H2O - L) for [M-H2O+H]+ / [M-H2O-H]-
        if tot_mass - H2O - lmass >= 24.0 and tot_el[2] >= min_at[2] + 1 and tot_el[1] >= min_at[1] + 2:
            prec_h2o_m.append(np.array([tot_mass - H2O - lmass], dtype=np.float64))
            prec_h2o_w.append(np.array([W_NL_PREC * 0.85 * lrel], dtype=np.float64))

    for i1, i2 in PRECURSOR_2STEP_PAIRS:
        if i1 == i2:
            if grp_counts[NEUTRAL_LOSSES[i1][2]] < 2:
                continue
        elif not (can_loss[i1] and can_loss[i2]):
            continue
        m12 = NEUTRAL_LOSSES[i1][1] + NEUTRAL_LOSSES[i2][1]
        if tot_mass - m12 < 24.0:
            continue
        el_ok = True
        for col in range(6):
            if tot_el[col] < NEUTRAL_LOSSES[i1][3][col] + NEUTRAL_LOSSES[i2][3][col]:
                el_ok = False
                break
        if el_ok:
            w12 = W_NL_PREC_2STEP * min(NEUTRAL_LOSSES[i1][4], NEUTRAL_LOSSES[i2][4])
            prec_nl_m.append(np.array([tot_mass - m12], dtype=np.float64))
            prec_nl_w.append(np.array([w12], dtype=np.float64))

    frag_mass, frag_weight = _dedup_mass_weight(out_m, out_w)
    nl_frag_mass, nl_frag_weight = _dedup_mass_weight(nl_f1_m, nl_f1_w)
    nl_prec_mass, nl_prec_weight = _dedup_mass_weight(prec_nl_m, prec_nl_w)
    nl_prec_h2o_mass, nl_prec_h2o_weight = _dedup_mass_weight(prec_h2o_m, prec_h2o_w)

    return PhysFragStructure(
        can_smiles=can_smi,
        neutral_mass=tot_mass,
        n_heavy=n_heavy,
        frag_mass=frag_mass,
        frag_weight=frag_weight,
        nl_frag_mass=nl_frag_mass,
        nl_frag_weight=nl_frag_weight,
        nl_prec_mass=nl_prec_mass,
        nl_prec_weight=nl_prec_weight,
        nl_prec_h2o_mass=nl_prec_h2o_mass,
        nl_prec_h2o_weight=nl_prec_h2o_weight,
    )


def structures_v3(smiles_list: Sequence[str], processes: int = 1, chunksize: int = 64) -> dict[str, PhysFragStructure | None]:
    """Deduplicated parallel structure fragmentation returning `{raw_smiles: PhysFragStructure | None}`."""
    uniq = sorted({s for s in smiles_list if isinstance(s, str) and s})
    if processes <= 1 or len(uniq) < 200:
        res = [structure_v3(s) for s in uniq]
    else:
        with get_context("spawn").Pool(processes=int(processes)) as pool:
            res = pool.map(structure_v3, uniq, chunksize=int(chunksize))
    return dict(zip(uniq, res))


# -------------------------------------------------------------------------------------------------------------- spectra

@dataclass(slots=True)
class PhysFragSpectrum:
    """Usable MS2 spectrum for `PhysFrag-v3` with Stein-Scott mass-intensity weights."""
    mz: np.ndarray          # ascending peak m/z
    w_ss: np.ndarray        # Stein-Scott normalized weights: sqrt(I) * sqrt(mz), sum=1
    w_int: np.ndarray       # sqrt(I) normalized weights, sum=1
    carriers: tuple[tuple[float, float], ...]  # (carrier_mass, carrier_weight)
    adduct: str
    is_water_loss_adduct: bool
    lo: float
    hi: float


def spectrum_v3(mz, intensity, precursor_mz, adduct) -> PhysFragSpectrum | None:
    """Prepare one usable MS2 spectrum across all 10 singly-charged monomer adducts."""
    a_str = norm_adduct(adduct) if isinstance(adduct, str) else None
    a = ADDUCTS.get(a_str) if a_str else None
    if a is None or abs(a[0]) != 1 or a[1] != 1 or precursor_mz is None or not np.isfinite(precursor_mz):
        return None
    mz_a = np.asarray(mz, dtype=np.float64)
    it_a = np.asarray(intensity, dtype=np.float64)
    ok = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0.0) & (mz_a > 0.0)
    mz_a, it_a = mz_a[ok], it_a[ok]
    if len(mz_a) == 0:
        return None
    order = np.argsort(mz_a, kind="stable")
    mz_a, it_a = mz_a[order], it_a[order]
    lo = float(mz_a.min())
    hi = float(precursor_mz) - BELOW_PRECURSOR
    keep = (it_a >= FLOOR * float(it_a.max())) & (mz_a <= hi)
    mz_a, it_a = mz_a[keep], it_a[keep]
    if len(mz_a) == 0:
        return None
    if len(mz_a) > MAX_PEAKS:
        top = np.sort(np.argsort(-it_a, kind="stable")[:MAX_PEAKS])
        mz_a, it_a = mz_a[top], it_a[top]

    sq_i = np.sqrt(it_a)
    w_int = sq_i / float(sq_i.sum())
    ss = sq_i * np.sqrt(mz_a)
    w_ss = ss / float(ss.sum())

    pos = a[0] > 0
    if a_str == "[M+Na]+":
        carriers = ((NA, 1.00), (PROTON, 0.90))
    elif a_str == "[M+K]+":
        carriers = ((K, 1.00), (PROTON, 0.90))
    elif pos:
        carriers = ((PROTON, 1.00),)
    else:
        carriers = ((-PROTON, 1.00),)

    is_h2o_add = a_str in ("[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-")
    return PhysFragSpectrum(
        mz=mz_a,
        w_ss=w_ss,
        w_int=w_int,
        carriers=carriers,
        adduct=a_str,
        is_water_loss_adduct=is_h2o_add,
        lo=lo,
        hi=hi,
    )


# ------------------------------------------------------------------------------------------------------------- matching

def build_ion_table_v3(
    structs: Sequence[PhysFragStructure | None],
    carrier: float,
    include_h2o_prec: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build sorted ion table `(ion_mz, cand_idx, ion_weight, is_core_frag)` for one carrier."""
    mzs, cands, ws, is_core = [], [], [], []
    for ci, s in enumerate(structs):
        if s is None:
            continue
        if len(s.frag_mass):
            for sh, sw in zip(FRAG_SHIFTS, FRAG_SHIFT_W):
                mzs.append(s.frag_mass + float(sh) * H_ATOM + carrier)
                cands.append(np.full(len(s.frag_mass), ci, dtype=np.int32))
                ws.append(s.frag_weight * float(sw))
                is_core.append(np.ones(len(s.frag_mass), dtype=np.int8))
        if len(s.nl_frag_mass):
            for sh, sw in zip(NL_FRAG_SHIFTS, NL_FRAG_SHIFT_W):
                mzs.append(s.nl_frag_mass + float(sh) * H_ATOM + carrier)
                cands.append(np.full(len(s.nl_frag_mass), ci, dtype=np.int32))
                ws.append(s.nl_frag_weight * float(sw))
                is_core.append(np.zeros(len(s.nl_frag_mass), dtype=np.int8))
        if len(s.nl_prec_mass):
            for sh, sw in zip(NL_PREC_SHIFTS, NL_PREC_SHIFT_W):
                mzs.append(s.nl_prec_mass + float(sh) * H_ATOM + carrier)
                cands.append(np.full(len(s.nl_prec_mass), ci, dtype=np.int32))
                ws.append(s.nl_prec_weight * float(sw))
                is_core.append(np.zeros(len(s.nl_prec_mass), dtype=np.int8))
        if include_h2o_prec and len(s.nl_prec_h2o_mass):
            for sh, sw in zip(NL_PREC_SHIFTS, NL_PREC_SHIFT_W):
                mzs.append(s.nl_prec_h2o_mass + float(sh) * H_ATOM + carrier)
                cands.append(np.full(len(s.nl_prec_h2o_mass), ci, dtype=np.int32))
                ws.append(s.nl_prec_h2o_weight * float(sw))
                is_core.append(np.zeros(len(s.nl_prec_h2o_mass), dtype=np.int8))

    if not mzs:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int8),
        )
    ion_mz = np.concatenate(mzs)
    ion_c = np.concatenate(cands)
    ion_w = np.concatenate(ws)
    ion_core = np.concatenate(is_core)
    ok = ion_mz > 10.0
    ion_mz, ion_c, ion_w, ion_core = ion_mz[ok], ion_c[ok], ion_w[ok], ion_core[ok]
    order = np.argsort(ion_mz, kind="mergesort")
    return ion_mz[order], ion_c[order], ion_w[order], ion_core[order]


def score_spectrum_v3(
    structs: Sequence[PhysFragStructure | None],
    sp: PhysFragSpectrum,
    tables: dict[tuple[float, bool], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    formula_keys: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Score all candidates against one `PhysFragSpectrum`.

    Returns dict of `(n_cand,)` float64 arrays:
      - `explained_ss`: Stein-Scott mass-weighted explained intensity (`sum w_ss * E`)
      - `explained_int`: sqrt(I)-weighted explained intensity (`sum w_int * E`)
      - `spec_log_pen`: `explained_ss - 0.04 * log1p(n_unique_theo_in_range)`
      - `spec_bg_excess`: analytical background-corrected `explained_ss - p_bg`
      - `spec_precision`: `sum_p E[c, p] / (n_unique_theo_in_range + 20.0)`
      - `neg_log_complexity`: `-log1p(n_unique_theo_in_range)` (orthogonal specificity term)
      - `frag_llr_ss`: prior-free (equal-weight within formula) Stein-Scott peak LLR
    """
    n_cand = len(structs)
    n_peaks = len(sp.mz)
    E = np.zeros((n_cand, n_peaks), dtype=np.float64)
    n_theo = np.zeros(n_cand, dtype=np.float64)
    eff_width_sum = np.zeros(n_cand, dtype=np.float64)

    tol_da = CUTOFF_PPM * 1e-6 * sp.mz  # exact 20 ppm half-window per peak
    span = max(sp.hi - sp.lo, 50.0)

    for carrier, cw in sp.carriers:
        tkey = (float(carrier), bool(sp.is_water_loss_adduct))
        if tables is not None and tkey in tables:
            ion_mz, ion_c, ion_w, _ = tables[tkey]
        else:
            tbl = build_ion_table_v3(structs, carrier, include_h2o_prec=sp.is_water_loss_adduct)
            if tables is not None:
                tables[tkey] = tbl
            ion_mz, ion_c, ion_w, _ = tbl

        if len(ion_mz) == 0:
            continue

        # Count theoretical ion complexity and analytical Gaussian background coverage in [lo, hi]
        a_rng = int(np.searchsorted(ion_mz, sp.lo - 1e-6, "left"))
        b_rng = int(np.searchsorted(ion_mz, sp.hi + 1e-6, "right"))
        if b_rng > a_rng:
            c_rng = ion_c[a_rng:b_rng]
            m_rng = ion_mz[a_rng:b_rng]
            w_rng = ion_w[a_rng:b_rng] * float(cw)
            # Effective Gaussian window width per ion = sqrt(2*pi) * sigma_ppm * 1e-6 * mz * w_ion
            ew = (_SQRT_2PI * SIGMA_PPM * 1e-6) * m_rng * w_rng
            n_theo += np.bincount(c_rng, minlength=n_cand).astype(np.float64)
            eff_width_sum += np.bincount(c_rng, weights=ew, minlength=n_cand)

        # Match peaks within exact 20 ppm cutoff using continuous Gaussian ppm kernel (sigma=7 ppm)
        lo_idx = np.searchsorted(ion_mz, sp.mz - tol_da, "left")
        hi_idx = np.searchsorted(ion_mz, sp.mz + tol_da, "right")
        cnt = hi_idx - lo_idx
        if int(cnt.sum()) == 0:
            continue
        peak_idx = np.repeat(np.arange(n_peaks, dtype=np.int64), cnt)
        hit_idx = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in zip(lo_idx, hi_idx) if b > a])
        ppm_err = ((sp.mz[peak_idx] - ion_mz[hit_idx]) / sp.mz[peak_idx]) * 1e6
        gauss = np.exp(-_INV_2SIGMA2 * (ppm_err * ppm_err))
        score_hit = (ion_w[hit_idx] * float(cw)) * gauss
        np.maximum.at(E, (ion_c[hit_idx], peak_idx), score_hit)

    exp_ss = E @ sp.w_ss
    exp_int = E @ sp.w_int

    # Analytical random-background coverage fraction: probability a random peak in [lo, hi] hits by chance
    p_bg = 1.0 - np.exp(-eff_width_sum / span)
    spec_bg_excess = exp_ss - p_bg
    neg_log_comp = -np.log1p(n_theo)
    spec_log_pen = exp_ss + 0.04 * neg_log_comp
    spec_precision = E.sum(axis=1) / (n_theo + 20.0)

    # Prior-free (equal-weight within formula) Stein-Scott peak LLR
    eps = 0.15
    frag_llr_ss = np.zeros(n_cand, dtype=np.float64)
    valid = np.array([s is not None for s in structs], dtype=bool)
    if valid.any():
        logE = np.log(eps + E)
        if formula_keys is None:
            v = np.flatnonzero(valid)
            ebar = E[v].mean(axis=0)
            frag_llr_ss[v] = (logE[v] - np.log(eps + ebar)) @ sp.w_ss
        else:
            fk = np.asarray(formula_keys)
            for k in np.unique(fk):
                v = np.flatnonzero((fk == k) & valid)
                if len(v) >= 2:
                    ebar = E[v].mean(axis=0)
                    frag_llr_ss[v] = (logE[v] - np.log(eps + ebar)) @ sp.w_ss

    # Zero out unreadable structures explicitly
    if not valid.all():
        bad = ~valid
        for arr in (exp_ss, exp_int, spec_bg_excess, neg_log_comp, spec_log_pen, spec_precision, frag_llr_ss):
            arr[bad] = np.nan

    return {
        "explained_ss": exp_ss,
        "explained_int": exp_int,
        "spec_bg_excess": spec_bg_excess,
        "spec_log_pen": spec_log_pen,
        "spec_precision": spec_precision,
        "neg_log_complexity": neg_log_comp,
        "frag_llr_ss": frag_llr_ss,
    }
