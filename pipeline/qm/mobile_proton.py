"""`QM-01` — `AIMNet2` Mobile-Proton & Deprotonation-Site Boltzmann Specialist.

Implements:
  1. Stereo-stripped protomer (`+1`, `mult=1`) & deprotomer (`-1`, `mult=1`) site enumeration
     (`K_sites <= 10` distinct sites) preserving intramolecular H-bond geometry via `MMFF94s`.
  2. Collision-energy-scaled Boltzmann site occupancies `p_i(CE)` with
     `k_B T_eff(CE) in [1.5, 6.0] kcal/mol` and proton-lock gap `dE_gap = E^(2) - E^(1)`.
  3. Explicit `(Observed MS2 Spectrum Peaks x Candidate Quantum Site Energetics)` coupling
     (`0%` spectrum-blind prior weight):
       - 1-bond heterolytic cleavages matched to MS2 peaks (`max(15 ppm, 5 mDa)`) weighted by
         adjacent site occupancy `p_i(CE)` and neutral `AIMNet2` bond polarization `|q_u - q_v|`.
       - 2-bond ring / Retro-Diels-Alder (RDA) cleavages weighted by ring Boltzmann occupancy.
       - Diagnostic neutral-loss (`-H2O`, `-CO`, `-CO2`) peak intensities weighted by matching
         functional-group site occupancies (`-OH`, `C=O`, `-COOH`/ester).
       - Proton-lock gap `dE_gap` coupled strictly to observed precursor survival yield `SY`.
  4. Strictly non-negative (`coef >= 0`) Conditional Log-Likelihood (CLL) rank-calibrated
     combiner with pure-NumPy JSON serialization (`0` `.joblib`).

Zero imports from `pipeline.results.*` or `legacy-pipeline`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Geometry import Point3D
from scipy.optimize import minimize

from pipeline.qm.aimnet_runner import QMInputItem, QMOutputItem
from pipeline.qm.conformers import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MMFF_MAX_ITERS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TIMEOUT_S,
    ConformerResult,
    generate_stereo_stripped_conformer,
    mol_is_aimnet_supported,
    strip_stereo_smiles,
)

RDLogger.DisableLog("rdApp.*")

PROTON_MASS = 1.0072764666
H_ATOM_MASS = 1.0078250322
H2O_MASS = 18.010564684
CO_MASS = 27.994914620
CO2_MASS = 43.989829240

POS_ADDUCTS: frozenset[str] = frozenset({
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
})
NEG_ADDUCTS: frozenset[str] = frozenset({
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M-H2O-H]-",
})

QM01_FEATURE_NAMES: tuple[str, ...] = (
    "qm_heterolytic_boltz_int",
    "qm_heterolytic_pol_int",
    "qm_heterolytic_joint_int",
    "qm_rda_boltz_int",
    "qm_nl_boltz_int",
    "qm_lock_sy_consistency",
)

# ------------------------------------------------------------------------------ site enumeration


@dataclass(frozen=True)
class IonSite:
    """One candidate protonation (`+1`) or deprotonation (`-1`) site on a stereo-stripped mol."""

    site_idx: int  # heavy-atom index in canonical stereo-stripped mol
    charge: int  # +1 or -1
    site_type: str  # e.g. "N_basic", "O_carbonyl", "O_hydroxyl", "O_ether", "S", "C_act", "OH_acidic", "NH", "SH", "CH_alpha"
    ion_smiles: str  # canonical stereo-stripped SMILES of the protomer/deprotomer


def _canonical_mol(smiles: str) -> tuple[str, Chem.Mol] | None:
    can = strip_stereo_smiles(smiles)
    if not can:
        return None
    mol = Chem.MolFromSmiles(can)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return can, mol


def _is_carbonyl_oxygen(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 8 or atom.GetDegree() != 1:
        return False
    b = atom.GetBonds()[0]
    return b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == 6


def _is_acidic_oh(atom: Chem.Atom) -> bool:
    """Carboxylic, enol, or phenolic O-H (higher acidity than aliphatic alcohol)."""
    if atom.GetAtomicNum() != 8 or atom.GetTotalNumHs() < 1:
        return False
    for nbr in atom.GetNeighbors():
        if nbr.GetIsAromatic():
            return True
        if nbr.GetAtomicNum() in (6, 15, 16):
            for b in nbr.GetBonds():
                other = b.GetOtherAtom(nbr)
                if other.GetIdx() != atom.GetIdx() and other.GetAtomicNum() == 8 and b.GetBondType() == Chem.BondType.DOUBLE:
                    return True
    return False


def _is_alpha_carbonyl_ch(atom: Chem.Atom) -> bool:
    """sp3 C-H adjacent to a carbonyl C=O."""
    if atom.GetAtomicNum() != 6 or atom.GetIsAromatic() or atom.GetTotalNumHs() < 1:
        return False
    for nbr in atom.GetNeighbors():
        if nbr.GetAtomicNum() == 6:
            for b in nbr.GetBonds():
                other = b.GetOtherAtom(nbr)
                if other.GetAtomicNum() == 8 and b.GetBondType() == Chem.BondType.DOUBLE:
                    return True
    return False


def build_protomer_smiles(mol: Chem.Mol, site_idx: int) -> str | None:
    """Build a sanitized `+1` protomer SMILES protonated at heavy atom `site_idx`."""
    atom0 = mol.GetAtomWithIdx(site_idx)
    z = atom0.GetAtomicNum()

    if z in (7, 8, 16):
        rw = Chem.RWMol(mol)
        a = rw.GetAtomWithIdx(site_idx)
        if a.GetFormalCharge() > 0:
            return None
        cur_h = a.GetTotalNumHs()
        a.SetFormalCharge(a.GetFormalCharge() + 1)
        a.SetNumExplicitHs(cur_h + 1)
        a.SetNoImplicit(True)
        try:
            Chem.SanitizeMol(rw)
            Chem.RemoveStereochemistry(rw)
            return Chem.MolToSmiles(rw, isomericSmiles=False, canonical=True)
        except Exception:
            return None

    if z == 6:
        # Activated aromatic/alkene carbon: protonate via Wheland / carbocation resonance
        # Kekulize a copy, convert one double bond (site_idx=nbr) to single, +1 H on site_idx, +1 charge on nbr
        rw = Chem.RWMol(mol)
        try:
            Chem.Kekulize(rw, clearAromaticFlags=True)
        except Exception:
            return None
        a = rw.GetAtomWithIdx(site_idx)
        dbl_bond = None
        nbr_idx = -1
        for b in a.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE:
                other = b.GetOtherAtom(a)
                if other.GetAtomicNum() == 6:
                    dbl_bond = b
                    nbr_idx = other.GetIdx()
                    break
        if dbl_bond is None or nbr_idx < 0:
            return None
        dbl_bond.SetBondType(Chem.BondType.SINGLE)
        a.SetNumExplicitHs(a.GetTotalNumHs() + 1)
        a.SetNoImplicit(True)
        nbr = rw.GetAtomWithIdx(nbr_idx)
        nbr.SetNumExplicitHs(nbr.GetTotalNumHs())
        nbr.SetFormalCharge(nbr.GetFormalCharge() + 1)
        nbr.SetNoImplicit(True)
        try:
            Chem.SanitizeMol(rw)
            Chem.RemoveStereochemistry(rw)
            return Chem.MolToSmiles(rw, isomericSmiles=False, canonical=True)
        except Exception:
            return None

    return None


def build_deprotomer_smiles(mol: Chem.Mol, site_idx: int) -> str | None:
    """Build a sanitized `-1` deprotomer SMILES deprotonated at heavy atom `site_idx`."""
    atom0 = mol.GetAtomWithIdx(site_idx)
    if atom0.GetTotalNumHs() < 1 or atom0.GetFormalCharge() < 0:
        return None
    rw = Chem.RWMol(mol)
    a = rw.GetAtomWithIdx(site_idx)
    cur_h = a.GetTotalNumHs()
    a.SetFormalCharge(a.GetFormalCharge() - 1)
    a.SetNumExplicitHs(cur_h - 1)
    a.SetNoImplicit(True)
    try:
        Chem.SanitizeMol(rw)
        Chem.RemoveStereochemistry(rw)
        return Chem.MolToSmiles(rw, isomericSmiles=False, canonical=True)
    except Exception:
        return None


def enumerate_protonation_sites(smiles: str, *, max_sites: int = 10) -> list[IonSite]:
    """Enumerate up to `max_sites` distinct `+1` protonation sites on a stereo-stripped molecule."""
    parsed = _canonical_mol(smiles)
    if parsed is None:
        return []
    _, mol = parsed
    if not mol_is_aimnet_supported(mol):
        return []

    sym_ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    candidates: list[tuple[int, int, str]] = []  # (priority, atom_idx, site_type)
    seen_sym: set[int] = set()

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        sr = sym_ranks[idx]
        if sr in seen_sym:
            continue
        z = atom.GetAtomicNum()
        if atom.GetFormalCharge() != 0:
            continue
        if z == 7 and atom.GetTotalValence() <= 3:
            candidates.append((0, idx, "N_basic"))
            seen_sym.add(sr)
        elif _is_carbonyl_oxygen(atom):
            candidates.append((1, idx, "O_carbonyl"))
            seen_sym.add(sr)
        elif z == 8 and atom.GetTotalNumHs() >= 1:
            candidates.append((2, idx, "O_hydroxyl"))
            seen_sym.add(sr)
        elif z == 8:
            candidates.append((3, idx, "O_ether"))
            seen_sym.add(sr)
        elif z == 16 and atom.GetTotalValence() <= 2:
            candidates.append((4, idx, "S_hetero"))
            seen_sym.add(sr)
        elif z == 6 and atom.GetTotalNumHs() >= 1:
            # Activated aromatic or alkene carbon (ortho/para/adjacent to O/N/S or double bond)
            has_pi = atom.GetIsAromatic() or any(
                b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds()
            )
            if has_pi:
                adj_het = any(n.GetAtomicNum() in (7, 8, 16) for n in atom.GetNeighbors())
                candidates.append((5 if adj_het else 6, idx, "C_activated"))
                seen_sym.add(sr)

    candidates.sort(key=lambda t: (t[0], t[1]))
    sites: list[IonSite] = []
    seen_smi: set[str] = set()
    for _, idx, stype in candidates:
        if len(sites) >= max_sites:
            break
        ion_smi = build_protomer_smiles(mol, idx)
        if ion_smi and ion_smi not in seen_smi:
            seen_smi.add(ion_smi)
            sites.append(IonSite(site_idx=idx, charge=+1, site_type=stype, ion_smiles=ion_smi))
    return sites


def enumerate_deprotonation_sites(smiles: str, *, max_sites: int = 10) -> list[IonSite]:
    """Enumerate up to `max_sites` distinct `-1` deprotonation sites on a stereo-stripped molecule."""
    parsed = _canonical_mol(smiles)
    if parsed is None:
        return []
    _, mol = parsed
    if not mol_is_aimnet_supported(mol):
        return []

    sym_ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    candidates: list[tuple[int, int, str]] = []
    seen_sym: set[int] = set()

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        sr = sym_ranks[idx]
        if sr in seen_sym:
            continue
        if atom.GetFormalCharge() != 0 or atom.GetTotalNumHs() < 1:
            continue
        z = atom.GetAtomicNum()
        if z == 8 and _is_acidic_oh(atom):
            candidates.append((0, idx, "OH_acidic"))
            seen_sym.add(sr)
        elif z == 16:
            candidates.append((1, idx, "SH_thiol"))
            seen_sym.add(sr)
        elif z == 8:
            candidates.append((2, idx, "OH_alcohol"))
            seen_sym.add(sr)
        elif z == 7:
            candidates.append((3, idx, "NH_acidic"))
            seen_sym.add(sr)
        elif z == 6 and _is_alpha_carbonyl_ch(atom):
            candidates.append((4, idx, "CH_alpha"))
            seen_sym.add(sr)

    candidates.sort(key=lambda t: (t[0], t[1]))
    sites: list[IonSite] = []
    seen_smi: set[str] = set()
    for _, idx, stype in candidates:
        if len(sites) >= max_sites:
            break
        ion_smi = build_deprotomer_smiles(mol, idx)
        if ion_smi and ion_smi not in seen_smi:
            seen_smi.add(ion_smi)
            sites.append(IonSite(site_idx=idx, charge=-1, site_type=stype, ion_smiles=ion_smi))
    return sites


def make_qm_cache_key(canonical_smiles: str, charge: int, site_idx: int) -> str:
    return f"{canonical_smiles}|q={int(charge)}|s={int(site_idx)}"


def _attach_neutral_conformer(
    canonical_smiles: str,
    neutral_conformer: ConformerResult,
) -> Chem.Mol | None:
    """Reconstruct `AddHs(mol)` carrying the exact cached neutral 3D coordinates."""
    if not neutral_conformer.ok or len(neutral_conformer.numbers) == 0:
        return None
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    mol_h = Chem.AddHs(mol)
    n_atoms = mol_h.GetNumAtoms()
    if n_atoms != len(neutral_conformer.numbers) or neutral_conformer.coords.shape != (n_atoms, 3):
        return None
    conf = Chem.Conformer(n_atoms)
    for i in range(n_atoms):
        x, y, z = neutral_conformer.coords[i]
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mol_h.AddConformer(conf, assignId=True)
    return mol_h


def _relax_and_extract(
    mol_ion: Chem.Mol,
    *,
    mmff_max_iters: int = 40,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Short local `MMFF94s` relaxation preserving the neutral 3D backbone conformer."""
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol_ion, mmffVariant="MMFF94s")
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_ion, props, confId=0)
            if ff is not None:
                ff.Minimize(maxIts=int(mmff_max_iters))
        elif AllChem.UFFHasAllMoleculeParams(mol_ion):
            ff = AllChem.UFFGetMoleculeForceField(mol_ion, confId=0)
            if ff is not None:
                ff.Minimize(maxIts=int(mmff_max_iters))
    except Exception:
        pass

    conf = mol_ion.GetConformer(0)
    n_atoms = mol_ion.GetNumAtoms()
    nums = np.array([a.GetAtomicNum() for a in mol_ion.GetAtoms()], dtype=np.int16)
    xyz = np.zeros((n_atoms, 3), dtype=np.float32)
    for i in range(n_atoms):
        pos = conf.GetAtomPosition(i)
        xyz[i, 0] = pos.x
        xyz[i, 1] = pos.y
        xyz[i, 2] = pos.z
    if not np.all(np.isfinite(xyz)):
        return None
    return nums, xyz


def build_neutral_anchored_protomer_coords(
    mol_h_neutral: Chem.Mol,
    site_idx: int,
    *,
    mmff_max_iters: int = 40,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build a `+1` protomer directly on `mol_h_neutral`'s 3D conformer (`~1.02 A` H placement + short MMFF94s).

    Preserves the neutral 3D backbone across all protomers, eliminating `3-10 kcal/mol`
    conformer-mismatch noise and avoiding redundant `ETKDGv3` runs.
    """
    atom0 = mol_h_neutral.GetAtomWithIdx(site_idx)
    z = atom0.GetAtomicNum()
    if z not in (6, 7, 8, 16):
        return None

    rw = Chem.RWMol(mol_h_neutral)
    conf = rw.GetConformer(0)
    p0 = conf.GetAtomPosition(site_idx)
    pos0 = np.array([p0.x, p0.y, p0.z], dtype=np.float64)

    # Open valence direction: opposite the sum of unit vectors to existing neighbors
    v_sum = np.zeros(3, dtype=np.float64)
    first_vec: np.ndarray | None = None
    for nbr in rw.GetAtomWithIdx(site_idx).GetNeighbors():
        pn = conf.GetAtomPosition(nbr.GetIdx())
        dv = np.array([pn.x, pn.y, pn.z], dtype=np.float64) - pos0
        nrm = float(np.linalg.norm(dv))
        if nrm > 1e-6:
            uv = dv / nrm
            v_sum += uv
            if first_vec is None:
                first_vec = uv

    v_norm = float(np.linalg.norm(v_sum))
    if v_norm > 1e-3:
        u_dir = -v_sum / v_norm
    elif first_vec is not None:
        ref = np.array([0.0, 0.0, 1.0]) if abs(first_vec[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u_dir = np.cross(first_vec, ref)
        u_dir /= max(float(np.linalg.norm(u_dir)), 1e-6)
    else:
        u_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    bond_len = 1.02 if z in (7, 8, 16) else 1.09
    new_pos = pos0 + bond_len * u_dir

    if z in (7, 8, 16):
        a = rw.GetAtomWithIdx(site_idx)
        if a.GetFormalCharge() > 0:
            return None
        a.SetFormalCharge(a.GetFormalCharge() + 1)
        h_idx = rw.AddAtom(Chem.Atom(1))
        rw.AddBond(site_idx, h_idx, Chem.BondType.SINGLE)
        conf.SetAtomPosition(h_idx, Point3D(float(new_pos[0]), float(new_pos[1]), float(new_pos[2])))
    else:
        try:
            Chem.Kekulize(rw, clearAromaticFlags=True)
        except Exception:
            return None
        a = rw.GetAtomWithIdx(site_idx)
        dbl_bond = None
        nbr_idx = -1
        for b in a.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE:
                other = b.GetOtherAtom(a)
                if other.GetAtomicNum() == 6:
                    dbl_bond = b
                    nbr_idx = other.GetIdx()
                    break
        if dbl_bond is None or nbr_idx < 0:
            return None
        dbl_bond.SetBondType(Chem.BondType.SINGLE)
        nbr_a = rw.GetAtomWithIdx(nbr_idx)
        nbr_a.SetFormalCharge(nbr_a.GetFormalCharge() + 1)
        h_idx = rw.AddAtom(Chem.Atom(1))
        rw.AddBond(site_idx, h_idx, Chem.BondType.SINGLE)
        conf.SetAtomPosition(h_idx, Point3D(float(new_pos[0]), float(new_pos[1]), float(new_pos[2])))

    mol_ion = rw.GetMol()
    try:
        Chem.SanitizeMol(mol_ion)
    except Exception:
        return None
    if Chem.GetFormalCharge(mol_ion) != +1:
        return None
    return _relax_and_extract(mol_ion, mmff_max_iters=mmff_max_iters)


def build_neutral_anchored_deprotomer_coords(
    mol_h_neutral: Chem.Mol,
    site_idx: int,
    *,
    mmff_max_iters: int = 40,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build a `-1` deprotomer directly from `mol_h_neutral`'s 3D conformer (remove H + short MMFF94s)."""
    a0 = mol_h_neutral.GetAtomWithIdx(site_idx)
    if a0.GetFormalCharge() < 0:
        return None
    h_neighbors = sorted(
        nbr.GetIdx() for nbr in a0.GetNeighbors() if nbr.GetAtomicNum() == 1
    )
    if not h_neighbors:
        return None
    h_remove = h_neighbors[0]

    rw = Chem.RWMol(mol_h_neutral)
    a = rw.GetAtomWithIdx(site_idx)
    a.SetFormalCharge(a.GetFormalCharge() - 1)
    rw.RemoveAtom(h_remove)
    mol_ion = rw.GetMol()
    try:
        Chem.SanitizeMol(mol_ion)
    except Exception:
        return None
    if Chem.GetFormalCharge(mol_ion) != -1:
        return None
    return _relax_and_extract(mol_ion, mmff_max_iters=mmff_max_iters)


def build_qm01_inputs_for_smiles(
    smiles: str,
    *,
    include_pos: bool = True,
    include_neg: bool = True,
    max_sites: int = 10,
    neutral_conformer: ConformerResult | None = None,
    random_seed: int = DEFAULT_RANDOM_SEED,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    mmff_max_iters: int = DEFAULT_MMFF_MAX_ITERS,
    ion_relax_iters: int = 40,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[QMInputItem]:
    """Generate neutral + neutral-anchored protomer (`+1`) + deprotomer (`-1`) `QMInputItem`s.

    All `+1`/`-1` ions are built directly on the cached stereo-stripped neutral 3D conformer
    followed by a short local `MMFF94s` relaxation (`ion_relax_iters=40`), ensuring consistent
    3D backbone geometry across sites and ~30-50x faster preparation.
    """
    can = strip_stereo_smiles(smiles)
    if not can:
        return []
    items: list[QMInputItem] = []

    if neutral_conformer is None:
        neutral_conformer = generate_stereo_stripped_conformer(
            can,
            random_seed=random_seed,
            max_attempts=max_attempts,
            mmff_max_iters=mmff_max_iters,
            timeout_s=timeout_s,
        )
    if not neutral_conformer.ok:
        return []

    items.append(
        QMInputItem(
            cache_key=make_qm_cache_key(can, 0, -1),
            canonical_smiles=can,
            site_idx=-1,
            charge=0,
            mult=1,
            numbers=neutral_conformer.numbers,
            coords=neutral_conformer.coords,
        )
    )

    mol_h_neutral = _attach_neutral_conformer(can, neutral_conformer)
    if mol_h_neutral is None:
        return items

    if include_pos:
        for site in enumerate_protonation_sites(can, max_sites=max_sites):
            res = build_neutral_anchored_protomer_coords(
                mol_h_neutral, site.site_idx, mmff_max_iters=ion_relax_iters
            )
            if res is not None:
                nums, xyz = res
                items.append(
                    QMInputItem(
                        cache_key=make_qm_cache_key(can, +1, site.site_idx),
                        canonical_smiles=can,
                        site_idx=site.site_idx,
                        charge=+1,
                        mult=1,
                        numbers=nums,
                        coords=xyz,
                    )
                )

    if include_neg:
        for site in enumerate_deprotonation_sites(can, max_sites=max_sites):
            res = build_neutral_anchored_deprotomer_coords(
                mol_h_neutral, site.site_idx, mmff_max_iters=ion_relax_iters
            )
            if res is not None:
                nums, xyz = res
                items.append(
                    QMInputItem(
                        cache_key=make_qm_cache_key(can, -1, site.site_idx),
                        canonical_smiles=can,
                        site_idx=site.site_idx,
                        charge=-1,
                        mult=1,
                        numbers=nums,
                        coords=xyz,
                    )
                )

    return items


# ------------------------------------------------------------------------------ Boltzmann physics


def effective_kbt_kcal(ce_ev: float | None) -> float:
    """Map collision energy `CE` (eV) to effective vibrational `k_B T_eff` in `[1.5, 6.0]` kcal/mol."""
    if ce_ev is None or not math.isfinite(float(ce_ev)) or float(ce_ev) <= 0.0:
        ce = 35.0
    else:
        ce = float(ce_ev)
    kbt = 1.5 + 4.5 * ((ce - 10.0) / 70.0)
    return float(min(6.0, max(1.5, kbt)))


@dataclass(frozen=True)
class BoltzmannSiteProfile:
    """CE-scaled Boltzmann site occupancies & proton-lock gap for one molecule + polarity."""

    site_occupancies: dict[int, float]  # heavy_atom_idx -> p_i(CE), sums to 1.0
    proton_lock_gap_kcal: float  # E^(2) - E^(1) >= 0.0
    entropy_nats: float  # -sum p_i ln p_i
    kbt_kcal: float
    n_valid_sites: int


def compute_boltzmann_occupancies(
    site_energies_kcal: Mapping[int, float],
    *,
    ce_ev: float | None = 35.0,
) -> BoltzmannSiteProfile:
    """Compute CE-scaled Boltzmann occupancies `p_i(CE)` and proton-lock gap `dE_gap`."""
    kbt = effective_kbt_kcal(ce_ev)
    valid = [(int(idx), float(e)) for idx, e in site_energies_kcal.items() if math.isfinite(float(e))]
    if not valid:
        return BoltzmannSiteProfile(
            site_occupancies={},
            proton_lock_gap_kcal=0.0,
            entropy_nats=0.0,
            kbt_kcal=kbt,
            n_valid_sites=0,
        )
    valid.sort(key=lambda t: (t[1], t[0]))
    e_min = valid[0][1]
    gap = float(valid[1][1] - valid[0][1]) if len(valid) >= 2 else 0.0

    logits = np.array([-(e - e_min) / kbt for _, e in valid], dtype=np.float64)
    logits -= np.max(logits)
    w = np.exp(logits)
    z = float(np.sum(w))
    probs = w / z if z > 0.0 else np.full(len(valid), 1.0 / len(valid), dtype=np.float64)

    occ = {idx: float(p) for (idx, _), p in zip(valid, probs)}
    ent = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    return BoltzmannSiteProfile(
        site_occupancies=occ,
        proton_lock_gap_kcal=max(0.0, gap),
        entropy_nats=max(0.0, ent),
        kbt_kcal=kbt,
        n_valid_sites=len(valid),
    )


# ------------------------------------------------------------------------------ cleavage graph & spectrum coupling


@dataclass(frozen=True)
class CandidateCleavageGraph:
    """Precomputed stereo-stripped cleavage topology for one candidate SMILES."""

    canonical_smiles: str
    n_heavy: int
    # 1-bond acyclic cleavages: (u, v, mass_a, mass_b, adj_atoms_u_v)
    one_bond_cleavages: tuple[tuple[int, int, float, float, tuple[int, ...]], ...]
    # 2-bond 6-membered ring RDA cleavages: (mass_a, mass_b, ring_site_atoms)
    rda_cleavages: tuple[tuple[float, float, tuple[int, ...]], ...]
    # Functional-group atom indices for diagnostic neutral losses
    oh_atoms: tuple[int, ...]
    carbonyl_o_atoms: tuple[int, ...]
    carboxyl_ester_o_atoms: tuple[int, ...]


def _subgraph_exact_mass(mol: Chem.Mol, atom_indices: Sequence[int]) -> float:
    """Exact monoisotopic mass of a heavy-atom subset including its attached implicit/explicit Hs."""
    pt = Chem.GetPeriodicTable()
    total = 0.0
    for idx in atom_indices:
        a = mol.GetAtomWithIdx(int(idx))
        total += pt.GetMostCommonIsotopeMass(a.GetAtomicNum())
        total += a.GetTotalNumHs() * H_ATOM_MASS
    return float(total)


def _connected_components_without_bonds(
    n_atoms: int,
    adj: list[list[tuple[int, int]]],
    excluded_bond_ids: set[int],
) -> list[list[int]]:
    visited = [False] * n_atoms
    comps: list[list[int]] = []
    for start in range(n_atoms):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, bid in adj[u]:
                if bid in excluded_bond_ids or visited[v]:
                    continue
                visited[v] = True
                stack.append(v)
        comps.append(comp)
    return comps


def build_candidate_cleavage_graph(smiles: str) -> CandidateCleavageGraph | None:
    """Build deterministic 1-bond heterolytic, 2-bond RDA, and neutral-loss site topology."""
    parsed = _canonical_mol(smiles)
    if parsed is None:
        return None
    can, mol = parsed
    n_heavy = mol.GetNumAtoms()
    if n_heavy == 0:
        return None

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_heavy)]
    for b in mol.GetBonds():
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        bid = b.GetIdx()
        adj[u].append((v, bid))
        adj[v].append((u, bid))

    one_bonds: list[tuple[int, int, float, float, tuple[int, ...]]] = []
    for b in mol.GetBonds():
        if b.IsInRing():
            continue
        bid = b.GetIdx()
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        comps = _connected_components_without_bonds(n_heavy, adj, {bid})
        if len(comps) != 2:
            continue
        ma = _subgraph_exact_mass(mol, comps[0])
        mb = _subgraph_exact_mass(mol, comps[1])
        # Atoms adjacent to the cleaved bond (distance <= 1) for mobile-proton activation
        nbrs = {u, v}
        for x, _ in adj[u]:
            nbrs.add(x)
        for x, _ in adj[v]:
            nbrs.add(x)
        one_bonds.append((u, v, ma, mb, tuple(sorted(nbrs))))

    # 2-bond RDA ring cleavages on 6-membered rings
    rda_list: list[tuple[float, float, tuple[int, ...]]] = []
    ring_info = mol.GetRingInfo()
    for ring_bonds in ring_info.BondRings():
        if len(ring_bonds) != 6:
            continue
        ring_atoms_set: set[int] = set()
        for bid in ring_bonds:
            b = mol.GetBondWithIdx(bid)
            ring_atoms_set.add(b.GetBeginAtomIdx())
            ring_atoms_set.add(b.GetEndAtomIdx())
        # Include exocyclic heteroatoms attached to the ring (e.g. pyrone C=O)
        site_atoms = set(ring_atoms_set)
        for aidx in ring_atoms_set:
            for nbr, _ in adj[aidx]:
                if mol.GetAtomWithIdx(nbr).GetAtomicNum() in (7, 8, 16):
                    site_atoms.add(nbr)
        site_tuple = tuple(sorted(site_atoms))
        rb = list(ring_bonds)
        for i in range(len(rb)):
            for j in range(i + 1, len(rb)):
                comps = _connected_components_without_bonds(n_heavy, adj, {rb[i], rb[j]})
                if len(comps) != 2:
                    continue
                ma = _subgraph_exact_mass(mol, comps[0])
                mb = _subgraph_exact_mass(mol, comps[1])
                rda_list.append((ma, mb, site_tuple))

    oh_atoms: list[int] = []
    carbonyl_o: list[int] = []
    carboxyl_ester_o: list[int] = []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        z = atom.GetAtomicNum()
        if z == 8:
            if atom.GetTotalNumHs() >= 1:
                oh_atoms.append(idx)
            if _is_carbonyl_oxygen(atom):
                carbonyl_o.append(idx)
                c_nbr = atom.GetNeighbors()[0]
                if any(
                    o2.GetIdx() != idx and o2.GetAtomicNum() == 8
                    for o2 in c_nbr.GetNeighbors()
                ):
                    carboxyl_ester_o.append(idx)
            elif any(
                c.GetAtomicNum() == 6
                and any(
                    b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(c).GetAtomicNum() == 8
                    for b in c.GetBonds()
                )
                for c in atom.GetNeighbors()
            ):
                carboxyl_ester_o.append(idx)

    return CandidateCleavageGraph(
        canonical_smiles=can,
        n_heavy=n_heavy,
        one_bond_cleavages=tuple(one_bonds),
        rda_cleavages=tuple(rda_list),
        oh_atoms=tuple(sorted(set(oh_atoms))),
        carbonyl_o_atoms=tuple(sorted(set(carbonyl_o))),
        carboxyl_ester_o_atoms=tuple(sorted(set(carboxyl_ester_o))),
    )


def _peak_tol_da(mz: float) -> float:
    return max(15e-6 * abs(mz), 0.005)


def _parse_ce_ev(raw_ce: Any) -> float:
    if raw_ce is None:
        return 35.0
    if isinstance(raw_ce, (int, float, np.floating, np.integer)):
        v = float(raw_ce)
        return v if math.isfinite(v) and v > 0.0 else 35.0
    try:
        arr = np.asarray(raw_ce, dtype=np.float64).reshape(-1)
        arr = arr[np.isfinite(arr) & (arr > 0.0)]
        if len(arr) > 0:
            return float(np.mean(arr))
    except Exception:
        pass
    return 35.0


def _adduct_polarity_sign(adduct: str) -> int:
    s = str(adduct or "").strip()
    if s in POS_ADDUCTS or s.endswith("]+"):
        return +1
    if s in NEG_ADDUCTS or s.endswith("]-"):
        return -1
    return 0


def score_spectrum_qm_interaction(
    graph: CandidateCleavageGraph,
    spectrum_rows: Sequence[Mapping[str, Any]],
    *,
    neutral_charges: np.ndarray | None,
    pos_site_energies_kcal: Mapping[int, float] | None = None,
    neg_site_energies_kcal: Mapping[int, float] | None = None,
) -> tuple[np.ndarray, bool]:
    """Compute the 6-element `(Observed MS2 Spectrum Peaks x Candidate QM)` feature vector.

    Returns `(features_6, is_missing)`:
      - `is_missing=True` (with all-zero vector) when no polarity-matched QM site energies
        are available for the query's spectra.
      - Zero spectrum-blind prior weight: every feature is explicitly coupled to observed
        MS2 peak masses/intensities or observed precursor survival yield.
    """
    n_feat = len(QM01_FEATURE_NAMES)
    if not spectrum_rows or graph is None:
        return np.zeros(n_feat, dtype=np.float64), True

    # Neutral partial charges on heavy atoms (RDKit AddHs preserves heavy atoms as indices 0..n_heavy-1)
    has_q = (
        neutral_charges is not None
        and len(neutral_charges) >= graph.n_heavy
        and bool(np.all(np.isfinite(neutral_charges[: graph.n_heavy])))
    )
    q_heavy = (
        np.asarray(neutral_charges[: graph.n_heavy], dtype=np.float64)
        if has_q
        else np.zeros(graph.n_heavy, dtype=np.float64)
    )

    spec_feats: list[np.ndarray] = []
    for row in spectrum_rows:
        adduct = str(row.get("adduct", ""))
        sign = _adduct_polarity_sign(adduct)
        if sign == +1:
            energies = pos_site_energies_kcal
        elif sign == -1:
            energies = neg_site_energies_kcal
        else:
            continue
        if not energies:
            continue

        mzs = np.asarray(row.get("ms2_mzs", []), dtype=np.float64).reshape(-1)
        ints = np.asarray(row.get("ms2_normalized_intensities", []), dtype=np.float64).reshape(-1)
        if len(mzs) == 0 or len(mzs) != len(ints):
            continue
        valid_pk = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs > 0.0)
        mzs = mzs[valid_pk]
        ints = ints[valid_pk]
        if len(mzs) == 0:
            continue

        prec_mz = float(row.get("precursor_mz", float("nan")))
        if not math.isfinite(prec_mz) or prec_mz <= 0.0:
            continue
        ce_ev = _parse_ce_ev(row.get("collision_energy_ev"))
        boltz = compute_boltzmann_occupancies(energies, ce_ev=ce_ev)
        if boltz.n_valid_sites == 0:
            continue
        occ = boltz.site_occupancies

        total_int = float(np.sum(ints))
        if total_int <= 0.0:
            continue

        # Precursor survival yield SY
        prec_mask = np.abs(mzs - prec_mz) <= max(_peak_tol_da(prec_mz), 0.5)
        sy = float(np.sum(ints[prec_mask]) / total_int)

        # Fragment peaks strictly below precursor
        frag_mask = (~prec_mask) & (mzs < prec_mz - 0.5)
        f_mzs = mzs[frag_mask]
        f_ints = ints[frag_mask]
        f_int_sum = float(np.sum(f_ints))

        # Precompute per-1-bond cleavage mass targets, site occupancy, and polarization
        # Each entry: (target_mz, p_bond, dq_bond)
        bond_targets_mz: list[float] = []
        bond_targets_p: list[float] = []
        bond_targets_dq: list[float] = []
        for u, v, ma, mb, nbrs in graph.one_bond_cleavages:
            p_b = min(1.0, sum(occ.get(a, 0.0) for a in nbrs))
            dq_b = float(abs(q_heavy[u] - q_heavy[v])) if has_q else 0.0
            for m_frag in (ma, mb):
                if m_frag < 20.0:
                    continue
                if sign == +1:
                    cands_mz = (m_frag + PROTON_MASS, m_frag - H_ATOM_MASS + PROTON_MASS, m_frag + PROTON_MASS - H2O_MASS)
                else:
                    cands_mz = (m_frag - PROTON_MASS, m_frag + H_ATOM_MASS - PROTON_MASS, m_frag - PROTON_MASS - H2O_MASS)
                for tmz in cands_mz:
                    if tmz > 15.0:
                        bond_targets_mz.append(tmz)
                        bond_targets_p.append(p_b)
                        bond_targets_dq.append(dq_b)

        rda_targets_mz: list[float] = []
        rda_targets_p: list[float] = []
        for ma, mb, site_atoms in graph.rda_cleavages:
            p_r = min(1.0, sum(occ.get(a, 0.0) for a in site_atoms))
            for m_frag in (ma, mb):
                if m_frag < 20.0:
                    continue
                if sign == +1:
                    cands_mz = (m_frag + PROTON_MASS, m_frag - H_ATOM_MASS + PROTON_MASS)
                else:
                    cands_mz = (m_frag - PROTON_MASS, m_frag + H_ATOM_MASS - PROTON_MASS)
                for tmz in cands_mz:
                    if tmz > 15.0:
                        rda_targets_mz.append(tmz)
                        rda_targets_p.append(p_r)

        bt_mz = np.asarray(bond_targets_mz, dtype=np.float64)
        bt_p = np.asarray(bond_targets_p, dtype=np.float64)
        bt_dq = np.asarray(bond_targets_dq, dtype=np.float64)
        rt_mz = np.asarray(rda_targets_mz, dtype=np.float64)
        rt_p = np.asarray(rda_targets_p, dtype=np.float64)

        het_boltz_num = 0.0
        het_pol_num = 0.0
        het_joint_num = 0.0
        rda_boltz_num = 0.0

        if f_int_sum > 0.0 and len(f_mzs) > 0:
            for mz_k, int_k in zip(f_mzs, f_ints):
                tol = _peak_tol_da(float(mz_k))
                if len(bt_mz) > 0:
                    hit = np.abs(bt_mz - mz_k) <= tol
                    if np.any(hit):
                        best_p = float(np.max(bt_p[hit]))
                        best_dq = float(np.max(bt_dq[hit]))
                        best_joint = float(np.max(bt_p[hit] * bt_dq[hit]))
                        het_boltz_num += float(int_k) * best_p
                        het_pol_num += float(int_k) * best_dq
                        het_joint_num += float(int_k) * best_joint
                if len(rt_mz) > 0:
                    rhit = np.abs(rt_mz - mz_k) <= tol
                    if np.any(rhit):
                        rda_boltz_num += float(int_k) * float(np.max(rt_p[rhit]))

            het_boltz_val = het_boltz_num / f_int_sum
            het_pol_val = het_pol_num / f_int_sum
            het_joint_val = het_joint_num / f_int_sum
            rda_boltz_val = rda_boltz_num / f_int_sum
        else:
            het_boltz_val = 0.0
            het_pol_val = 0.0
            het_joint_val = 0.0
            rda_boltz_val = 0.0

        # Diagnostic neutral-loss coupling (-H2O, -CO, -CO2)
        p_oh = min(1.0, sum(occ.get(a, 0.0) for a in graph.oh_atoms))
        p_co = min(1.0, sum(occ.get(a, 0.0) for a in graph.carbonyl_o_atoms))
        p_co2 = min(1.0, sum(occ.get(a, 0.0) for a in graph.carboxyl_ester_o_atoms))

        def _nl_intensity(loss_da: float) -> float:
            target = prec_mz - loss_da
            if target <= 15.0 or len(f_mzs) == 0:
                return 0.0
            hit = np.abs(f_mzs - target) <= _peak_tol_da(target)
            return float(np.sum(f_ints[hit]) / total_int) if np.any(hit) else 0.0

        nl_boltz_val = (
            _nl_intensity(H2O_MASS) * p_oh
            + _nl_intensity(CO_MASS) * p_co
            + _nl_intensity(CO2_MASS) * p_co2
        )

        # Proton-lock gap coupled strictly to observed precursor survival yield SY
        # s_lock in [0, 1): high gap -> high survival; low gap -> high fragmentation (1 - SY)
        s_lock = math.tanh(boltz.proton_lock_gap_kcal / 10.0)
        lock_sy_consistency = s_lock * sy + (1.0 - s_lock) * (1.0 - sy)

        spec_feats.append(
            np.array(
                [
                    het_boltz_val,
                    het_pol_val,
                    het_joint_val,
                    rda_boltz_val,
                    nl_boltz_val,
                    lock_sy_consistency,
                ],
                dtype=np.float64,
            )
        )

    if not spec_feats:
        return np.zeros(n_feat, dtype=np.float64), True
    return np.mean(np.stack(spec_feats, axis=0), axis=0), False


def center_shortlist_features(
    raw_features: np.ndarray,
    qm_missing: np.ndarray,
    group_ids: np.ndarray,
) -> np.ndarray:
    """Shortlist-mean impute missing rows (`qm_missing == True`) and center within each query.

    Guarantees:
      - Any molecule with `qm_missing == True` receives exact `0.0` centered features.
      - Any query where all candidates are missing receives exact `0.0`.
    """
    x = np.asarray(raw_features, dtype=np.float64).copy()
    miss = np.asarray(qm_missing, dtype=bool)
    gids = np.asarray(group_ids)
    out = np.zeros_like(x, dtype=np.float64)

    _, inv = np.unique(gids, return_inverse=True)
    n_groups = int(inv.max()) + 1 if len(inv) > 0 else 0
    for g in range(n_groups):
        idx = np.flatnonzero(inv == g)
        valid = idx[~miss[idx]]
        if len(valid) == 0:
            continue
        mean_v = np.mean(x[valid], axis=0)
        out[valid] = x[valid] - mean_v
        # Missing rows stay exact 0.0 (shortlist-mean imputed -> centered to 0.0)
    return out


# ------------------------------------------------------------------------------ non-negative CLL combiner


@dataclass
class NonNegativeQMCombiner:
    """Strictly non-negative (`coef >= 0`) rank-calibrated combiner with pure-NumPy JSON export.

    Adds `delta = (X_centered / scale) @ coef` onto frozen `base_score` (`0%` prior shrinkage).
    """

    feature_names: tuple[str, ...]
    coef: np.ndarray  # shape (D,), strictly >= 0.0
    scale: np.ndarray  # shape (D,), strictly > 0.0
    l2_reg: float = 1.0
    max_coef: float = 5.0

    def __post_init__(self) -> None:
        self.coef = np.asarray(self.coef, dtype=np.float64)
        self.scale = np.asarray(self.scale, dtype=np.float64)
        if np.any(self.coef < 0.0):
            raise ValueError(f"NonNegativeQMCombiner requires coef >= 0, got {self.coef}")
        if np.any(self.scale <= 0.0) or not np.all(np.isfinite(self.scale)):
            raise ValueError(f"NonNegativeQMCombiner requires finite scale > 0, got {self.scale}")

    def predict_delta(self, x_centered: np.ndarray) -> np.ndarray:
        x = np.asarray(x_centered, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected shape (N, {len(self.feature_names)}), got {x.shape}")
        return (x / self.scale[None, :]) @ self.coef

    @classmethod
    def fit(
        cls,
        x_centered: np.ndarray,
        base_scores: np.ndarray,
        is_answer: np.ndarray,
        group_ids: np.ndarray,
        *,
        feature_names: Sequence[str] = QM01_FEATURE_NAMES,
        l2_reg: float = 1.0,
        max_coef: float = 5.0,
    ) -> "NonNegativeQMCombiner":
        """Fit `coef >= 0` minimizing L2-regularized within-query Conditional Log-Likelihood."""
        x = np.asarray(x_centered, dtype=np.float64)
        base = np.asarray(base_scores, dtype=np.float64)
        y = np.asarray(is_answer, dtype=bool)
        gids = np.asarray(group_ids)

        d = x.shape[1]
        std = np.std(x, axis=0)
        scale = np.where(std > 1e-8, std, 1.0)
        xs = x / scale[None, :]

        # Build group index slices for queries that have >=1 answer and >=2 candidates
        _, inv = np.unique(gids, return_inverse=True)
        n_groups = int(inv.max()) + 1 if len(inv) > 0 else 0
        groups: list[tuple[np.ndarray, np.ndarray]] = []
        for g in range(n_groups):
            idx = np.flatnonzero(inv == g)
            if len(idx) < 2:
                continue
            ans_pos = np.flatnonzero(y[idx])
            if len(ans_pos) == 0:
                continue
            groups.append((idx, ans_pos))

        if not groups:
            return cls(
                feature_names=tuple(feature_names),
                coef=np.zeros(d, dtype=np.float64),
                scale=scale,
                l2_reg=float(l2_reg),
                max_coef=float(max_coef),
            )

        n_q = float(len(groups))

        def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            loss = 0.0
            grad = np.zeros(d, dtype=np.float64)
            for idx, ans_pos in groups:
                s = base[idx] + xs[idx] @ w
                s_max = float(np.max(s))
                ex = np.exp(s - s_max)
                z = float(np.sum(ex))
                p = ex / z
                p_ans = float(np.sum(p[ans_pos]))
                loss -= math.log(max(p_ans, 1e-15))
                # Gradient of -log(sum_{a in A} exp(s_a) / sum_j exp(s_j))
                w_ans = p[ans_pos] / max(p_ans, 1e-15)
                expected_x = p @ xs[idx]
                ans_x = w_ans @ xs[idx[ans_pos]]
                grad += expected_x - ans_x
            loss = loss / n_q + 0.5 * float(l2_reg) * float(np.sum(w * w))
            grad = grad / n_q + float(l2_reg) * w
            return loss, grad

        res = minimize(
            _loss_and_grad,
            x0=np.zeros(d, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, float(max_coef))] * d,
            options={"maxiter": 200, "ftol": 1e-10},
        )
        w_opt = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, float(max_coef))
        return cls(
            feature_names=tuple(feature_names),
            coef=w_opt,
            scale=scale,
            l2_reg=float(l2_reg),
            max_coef=float(max_coef),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "qm01_nonneg_combiner/v1",
            "feature_names": list(self.feature_names),
            "coef": [float(v) for v in self.coef],
            "scale": [float(v) for v in self.scale],
            "l2_reg": float(self.l2_reg),
            "max_coef": float(self.max_coef),
        }

    def save_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NonNegativeQMCombiner":
        return cls(
            feature_names=tuple(str(x) for x in data["feature_names"]),
            coef=np.asarray(data["coef"], dtype=np.float64),
            scale=np.asarray(data["scale"], dtype=np.float64),
            l2_reg=float(data.get("l2_reg", 1.0)),
            max_coef=float(data.get("max_coef", 5.0)),
        )

    @classmethod
    def load_json(cls, path: Path) -> "NonNegativeQMCombiner":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
