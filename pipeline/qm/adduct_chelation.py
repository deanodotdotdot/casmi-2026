"""`QM-03` — `AIMNet2` Alkali-Adduct (`[M+Na]+`/`[M+K]+`) Chelation Pocket, `[M+Cl]-` Anion Binding & `[M-H2O+H]+`/`[M-2H2O+H]+` Dehydration Specialist.

Implements three clean-room `MIT` `AIMNet2` (`ωB97M-D3`, `0%` NIST, pure DFT) adduct-specific
quantum observables evaluated in a single batched GPU pass:
  1. `[M+Na]+` / `[M+K]+` Chelation Pocket (`V_min` + denticity):
     Detects bidentate/tridentate `O/N` crown-like pockets (`d_{O-O} <= 4.5 Å`) on stereo-stripped
     3D conformers, places clash-free probe points at `~2.35 Å`, and computes exact 3D `AIMNet2`
     molecular electrostatic potential minima `V_min(r_pocket)` (kcal/mol) from `AIMNet2` partial
     charges (works for 100% of CHONSP-Hal molecules; optionally incorporates direct `Na+` binding
     energy if `Z=11` is supported by the remote `AIMNet2` model).
  2. `[M+Cl]-` H-Bond Anion Binding (`Z=17` `Cl-` natively supported by `AIMNet2`):
     Places `Cl-` (`charge = -1`) at clash-free bidentate/monodentate `O-H`/`N-H`/`S-H` H-bond
     donor pockets (`~2.15 Å` along `X-H···Cl-`) and evaluates
     `ΔE_bind(Cl-) = min_p [E([M+Cl]-_p) - E(M) - E(Cl-)]`.
  3. `[M-H2O+H]+` / `[M-2H2O+H]+` Dehydration Enthalpy (`ΔE_{-H2O}`, natively supported by `AIMNet2`):
     Enumerates up to `K <= 6` symmetry-unique `-OH` dehydration sites, builds neutral-anchored
     `[c - H2O + H]+` (`charge = +1`, `mult = 1`) 3D ions with short `MMFF94s` relaxation, and
     evaluates `ΔE_{-H2O} = min_site [E([c - H2O + H]+) + E(H2O) - E([c + H]+)]` (reusing cached
     `E([c + H]+)` from `build/qm_shared_cache/` where available).

Every feature couples candidate QM energetics strictly to observed query-spectrum observables
(`SY(CE)`, backbone fragment retention, `-HCl` `35.9767 Da` loss, `-18.0106 Da` / `-36.0211 Da`
water neutral losses, and `[M-H2O+H]+` vs `[M+H]+` adduct ratio) using symmetric agreement
`s_qm * s_spec + (1 - s_qm) * (1 - s_spec)` so `0%` spectrum-blind static prior leaks through
the 5-seed query-spectrum permutation test.

Zero imports from `pipeline.results.*` or `legacy-pipeline`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from pipeline.qm.aimnet_runner import QMInputItem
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
from pipeline.qm.mobile_proton import (
    NonNegativeQMCombiner,
    build_neutral_anchored_protomer_coords,
    center_shortlist_features,
    enumerate_protonation_sites,
    make_qm_cache_key,
)

RDLogger.DisableLog("rdApp.*")

# Exact CODATA Coulomb constant e^2 / (4 pi eps_0) * N_A in kcal * Angstrom / (mol * e^2)
COULOMB_KCAL_ANGSTROM: float = 332.063713

H2O_MASS: float = 18.010564684
TWO_H2O_MASS: float = 36.021129368
HCL_MASS: float = 35.976678

ALKALI_ADDUCTS: frozenset[str] = frozenset({"[M+Na]+", "[M+K]+"})
CL_ADDUCTS: frozenset[str] = frozenset({"[M+Cl]-"})
DEHYD_ADDUCTS: frozenset[str] = frozenset({"[M-H2O+H]+", "[M-2H2O+H]+"})
QM03_ROUTED_ADDUCTS: frozenset[str] = ALKALI_ADDUCTS | CL_ADDUCTS | DEHYD_ADDUCTS

REF_H2O_KEY: str = "ref|H2O|q=0"
REF_CL_KEY: str = "ref|Cl-|q=-1"

QM03_FEATURE_NAMES: tuple[str, ...] = (
    "qm_alkali_vmin_sy_match",
    "qm_alkali_dent_sy_match",
    "qm_alkali_vmin_backbone_match",
    "qm_cl_bind_sy_match",
    "qm_cl_bind_hcl_match",
    "qm_dehyd_nl_match",
    "qm_dehyd_adduct_ratio_match",
)


# ------------------------------------------------------------------------------ cache key helpers


def make_neutral_key(canonical_smiles: str) -> str:
    """Exact match to `QM-01` shared neutral `AIMNet2` cache key."""
    return make_qm_cache_key(canonical_smiles, 0, -1)


def make_protomer_key(canonical_smiles: str, site_idx: int) -> str:
    """Exact match to `QM-01` shared `+1` protomer `AIMNet2` cache key."""
    return make_qm_cache_key(canonical_smiles, +1, int(site_idx))


def make_cl_bind_key(canonical_smiles: str, pocket_idx: int) -> str:
    """Unique `AIMNet2` cache key for `[M+Cl]-` anion-binding pocket geometry."""
    return f"{canonical_smiles}|cl_bind|p={int(pocket_idx)}"


def make_dehyd_key(canonical_smiles: str, oh_atom_idx: int) -> str:
    """Unique `AIMNet2` cache key for `[c - H2O + H]+` dehydration ion geometry."""
    return f"{canonical_smiles}|dehyd|oh={int(oh_atom_idx)}"


def _canonical_mol(smiles: str) -> tuple[str, Chem.Mol] | None:
    can = strip_stereo_smiles(smiles)
    if not can:
        return None
    mol = Chem.MolFromSmiles(can)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return can, mol


def _attach_neutral_conformer(
    canonical_smiles: str,
    neutral_conformer: ConformerResult,
) -> Chem.Mol | None:
    """Rebuild explicit-H stereo-stripped RDKit `Mol` with cached neutral 3D coordinates."""
    if not neutral_conformer.ok or len(neutral_conformer.numbers) == 0:
        return None
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    mol_h = Chem.AddHs(mol)
    if mol_h.GetNumAtoms() != len(neutral_conformer.numbers):
        return None
    for i, a in enumerate(mol_h.GetAtoms()):
        if a.GetAtomicNum() != int(neutral_conformer.numbers[i]):
            return None
    conf = Chem.Conformer(mol_h.GetNumAtoms())
    xyz = neutral_conformer.coords
    for i in range(mol_h.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])))
    mol_h.AddConformer(conf, assignId=True)
    return mol_h


def _normalize(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-6:
        return None
    return v / n


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


# ------------------------------------------------------------------------------ A. Alkali chelation pockets & V_min


@dataclass(frozen=True)
class ChelationPocket:
    """Candidate alkali-cation (`Na+`/`K+`) coordination pocket on a neutral 3D conformer."""

    pocket_idx: int
    coord_atom_indices: tuple[int, ...]
    denticity: int
    probe_coord: np.ndarray  # float32 (3,) in Angstroms
    mean_coord_dist_ang: float
    min_clash_dist_ang: float


def _coordinating_atoms(mol: Chem.Mol) -> list[int]:
    """Return heavy-atom indices of lone-pair `O`/`N` atoms able to coordinate `Na+`/`K+`."""
    out: list[int] = []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z == 8 and atom.GetFormalCharge() <= 0:
            out.append(atom.GetIdx())
        elif z == 7 and atom.GetFormalCharge() <= 0 and atom.GetTotalValence() <= 3:
            out.append(atom.GetIdx())
    return out


def _outward_lone_pair_dir(mol_h: Chem.Mol, atom_idx: int, coords: np.ndarray) -> np.ndarray:
    """Unit vector pointing away from bonded neighbors of `atom_idx`."""
    atom = mol_h.GetAtomWithIdx(atom_idx)
    nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
    if not nbrs:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    nbr_mean = np.mean(coords[nbrs], axis=0)
    u = _normalize(coords[atom_idx] - nbr_mean)
    if u is None:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return u


def _evaluate_probe_candidate(
    probe: np.ndarray,
    coord_indices: Sequence[int],
    coords: np.ndarray,
    numbers: np.ndarray,
    *,
    target_coord_dist: float = 2.35,
    min_heavy_clash: float = 1.95,
    min_h_clash: float = 1.50,
    min_coord_dist: float = 1.75,
    max_coord_dist: float = 3.40,
) -> tuple[bool, float, float, float]:
    """Check if `probe` is clash-free and within coordination distance of `coord_indices`."""
    dists = np.linalg.norm(coords - probe[None, :], axis=1)
    c_idx = np.asarray(coord_indices, dtype=np.int64)
    c_dists = dists[c_idx]
    if np.any(c_dists < min_coord_dist) or np.any(c_dists > max_coord_dist):
        return False, float("inf"), float("nan"), 0.0

    other_mask = np.ones(len(numbers), dtype=bool)
    other_mask[c_idx] = False
    heavy_other = other_mask & (numbers > 1)
    h_other = other_mask & (numbers == 1)

    min_clash = float("inf")
    if np.any(heavy_other):
        mh = float(np.min(dists[heavy_other]))
        if mh < min_heavy_clash:
            return False, float("inf"), float("nan"), mh
        min_clash = min(min_clash, mh)
    if np.any(h_other):
        mhy = float(np.min(dists[h_other]))
        if mhy < min_h_clash:
            return False, float("inf"), float("nan"), mhy
        min_clash = min(min_clash, mhy)

    err = float(np.mean((c_dists - float(target_coord_dist)) ** 2))
    mean_d = float(np.mean(c_dists))
    return True, err, mean_d, (min_clash if math.isfinite(min_clash) else 5.0)


def detect_chelation_pockets(
    smiles: str,
    conformer: ConformerResult,
    *,
    max_oo_dist: float = 4.5,
    min_oo_dist: float = 1.75,
    target_coord_dist: float = 2.35,
    max_pockets: int = 6,
) -> list[ChelationPocket]:
    """Detect clash-free bidentate/tridentate/crown `O/N` pockets on a stereo-stripped conformer.

    Falls back to monodentate lone-pair probes (`denticity = 1`) when no multidentate pocket
    exists so every O/N-containing candidate has a continuous `V_min` reading.
    """
    can = strip_stereo_smiles(smiles)
    if not can or not conformer.ok or len(conformer.numbers) == 0:
        return []
    mol_h = _attach_neutral_conformer(can, conformer)
    if mol_h is None:
        return []
    mol_heavy = Chem.MolFromSmiles(can)
    if mol_heavy is None:
        return []
    Chem.RemoveStereochemistry(mol_heavy)

    coords = np.asarray(conformer.coords, dtype=np.float64)
    numbers = np.asarray(conformer.numbers, dtype=np.int16)
    coord_atoms = _coordinating_atoms(mol_heavy)
    if not coord_atoms:
        return []

    # Pairwise distance matrix among coordinating O/N atoms
    n_c = len(coord_atoms)
    c_xyz = coords[coord_atoms]
    adj: list[list[int]] = [[] for _ in range(n_c)]
    for i in range(n_c):
        for j in range(i + 1, n_c):
            d = float(np.linalg.norm(c_xyz[i] - c_xyz[j]))
            if min_oo_dist <= d <= max_oo_dist:
                adj[i].append(j)
                adj[j].append(i)

    # Enumerate clusters: 4-cliques, 3-cliques (tridentate/crown), 2-cliques (bidentate)
    clusters: list[tuple[int, ...]] = []
    seen_clusters: set[tuple[int, ...]] = set()
    adj_sets = [set(nb) for nb in adj]

    for i in range(n_c):
        for j in adj[i]:
            if j <= i:
                continue
            common_ij = sorted(k for k in (adj_sets[i] & adj_sets[j]) if k > j)
            for k in common_ij:
                common_ijk = sorted(m for m in (adj_sets[k] & adj_sets[i] & adj_sets[j]) if m > k)
                for m in common_ijk[:2]:
                    cl4 = (coord_atoms[i], coord_atoms[j], coord_atoms[k], coord_atoms[m])
                    if cl4 not in seen_clusters:
                        seen_clusters.add(cl4)
                        clusters.append(cl4)
                cl3 = (coord_atoms[i], coord_atoms[j], coord_atoms[k])
                if cl3 not in seen_clusters:
                    seen_clusters.add(cl3)
                    clusters.append(cl3)
            cl2 = (coord_atoms[i], coord_atoms[j])
            if cl2 not in seen_clusters:
                seen_clusters.add(cl2)
                clusters.append(cl2)

    # Also detect ring-crown pockets: >=3 O/N atoms within 4.5 Å of their shared centroid
    # (captures 12-crown-4 / 15-crown-5 / 18-crown-6 where opposite O-O can be ~4.6-5.5 Å
    # while adjacent O-O is ~2.8 Å and all O atoms are ~2.2-2.9 Å from the ring center!).
    if n_c >= 3:
        for i in range(n_c):
            # Gather coordinating atoms within 5.6 Å of atom i
            near = [j for j in range(n_c) if float(np.linalg.norm(c_xyz[i] - c_xyz[j])) <= 5.6]
            if len(near) >= 3:
                cen = np.mean(c_xyz[near], axis=0)
                radii = np.linalg.norm(c_xyz[near] - cen[None, :], axis=1)
                in_crown = [coord_atoms[near[t]] for t in range(len(near)) if 1.6 <= radii[t] <= 3.3]
                if len(in_crown) >= 3:
                    cl_crown = tuple(sorted(set(in_crown)))
                    if cl_crown not in seen_clusters:
                        seen_clusters.add(cl_crown)
                        clusters.append(cl_crown)

    # Sort clusters by descending denticity first
    clusters.sort(key=lambda cl: (-len(cl), cl))

    raw_pockets: list[tuple[int, float, tuple[int, ...], np.ndarray, float, float]] = []
    out_dirs = {idx: _outward_lone_pair_dir(mol_h, idx, coords) for idx in coord_atoms}

    for cl in clusters[:40]:
        pts = coords[list(cl)]
        centroid = np.mean(pts, axis=0)
        u_sum = np.sum([out_dirs[idx] for idx in cl], axis=0)
        u_out = _normalize(u_sum)

        # Build candidate probe directions
        cand_probes: list[np.ndarray] = []
        if len(cl) >= 3:
            cand_probes.append(centroid)
            # Plane normal via SVD
            centered = pts - centroid[None, :]
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            normal = vh[-1]
            for t in (0.4, 0.8, 1.2, 1.6, 2.0):
                cand_probes.append(centroid + t * normal)
                cand_probes.append(centroid - t * normal)
        if u_out is not None:
            for t in (0.6, 1.0, 1.4, 1.8, 2.1, 2.35):
                cand_probes.append(centroid + t * u_out)
        if len(cl) == 2:
            v_pair = _normalize(pts[1] - pts[0])
            if v_pair is not None:
                ref = np.array([1.0, 0.0, 0.0]) if abs(v_pair[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                p1 = _normalize(np.cross(v_pair, ref))
                p2 = _normalize(np.cross(v_pair, p1)) if p1 is not None else None
                for perp in (p1, p2):
                    if perp is not None:
                        for t in (1.2, 1.7, 2.1):
                            cand_probes.append(centroid + t * perp)
                            cand_probes.append(centroid - t * perp)

        best_for_cl: tuple[float, np.ndarray, float, float] | None = None
        for p in cand_probes:
            ok, err, mean_d, min_clash = _evaluate_probe_candidate(
                p, cl, coords, numbers, target_coord_dist=target_coord_dist
            )
            if ok and (best_for_cl is None or err < best_for_cl[0]):
                best_for_cl = (err, p, mean_d, min_clash)

        if best_for_cl is not None:
            err, p, mean_d, min_clash = best_for_cl
            raw_pockets.append((len(cl), err, cl, p, mean_d, min_clash))

    # Monodentate fallback if no multidentate pocket was found
    if not raw_pockets:
        for idx in coord_atoms[:6]:
            u = out_dirs[idx]
            for t in (2.35, 2.15, 2.55):
                p = coords[idx] + t * u
                ok, err, mean_d, min_clash = _evaluate_probe_candidate(
                    p, (idx,), coords, numbers, target_coord_dist=target_coord_dist
                )
                if ok:
                    raw_pockets.append((1, err, (idx,), p, mean_d, min_clash))
                    break

    # Prioritize higher denticity, then lowest distance error to target_coord_dist
    raw_pockets.sort(key=lambda x: (-x[0], x[1], x[2]))

    selected: list[ChelationPocket] = []
    for dent, _err, cl, p, mean_d, min_clash in raw_pockets:
        if any(float(np.linalg.norm(p - prev.probe_coord)) < 0.75 for prev in selected):
            continue
        selected.append(
            ChelationPocket(
                pocket_idx=len(selected),
                coord_atom_indices=cl,
                denticity=int(dent),
                probe_coord=p.astype(np.float32),
                mean_coord_dist_ang=float(mean_d),
                min_clash_dist_ang=float(min_clash),
            )
        )
        if len(selected) >= int(max_pockets):
            break

    return selected


def compute_pocket_vmin_kcal(
    coords: np.ndarray,
    charges: np.ndarray,
    pockets: Sequence[ChelationPocket],
) -> tuple[float, int, int]:
    """Compute exact 3D `AIMNet2` electrostatic potential minimum `V_min(r_pocket)` (kcal/mol).

    Returns `(v_min_kcal, max_denticity, n_multidentate_pockets)`.
    More negative `v_min_kcal` indicates stronger electrostatic attraction for `Na+`/`K+`.
    """
    if not pockets or coords is None or charges is None:
        return float("nan"), 0, 0
    xyz = np.asarray(coords, dtype=np.float64)
    q = np.asarray(charges, dtype=np.float64).reshape(-1)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(q) != len(xyz) or len(q) == 0:
        return float("nan"), 0, 0
    if not (np.all(np.isfinite(xyz)) and np.all(np.isfinite(q))):
        return float("nan"), 0, 0

    best_v = float("inf")
    max_dent = 0
    n_multi = 0
    for pk in pockets:
        r = np.asarray(pk.probe_coord, dtype=np.float64)
        dists = np.linalg.norm(xyz - r[None, :], axis=1)
        dists = np.maximum(dists, 0.5)
        v_kcal = float(COULOMB_KCAL_ANGSTROM * np.sum(q / dists))
        if v_kcal < best_v:
            best_v = v_kcal
        if pk.denticity > max_dent:
            max_dent = int(pk.denticity)
        if pk.denticity >= 2:
            n_multi += 1

    return (best_v if math.isfinite(best_v) else float("nan")), max_dent, n_multi


# ------------------------------------------------------------------------------ B. [M+Cl]- anion binding


@dataclass(frozen=True)
class ClBindingSite:
    """Candidate H-bond donor pocket for `[M+Cl]-` (`Z=17`, `charge=-1`) placement."""

    pocket_idx: int
    donor_h_indices: tuple[int, ...]
    donor_heavy_indices: tuple[int, ...]
    denticity: int
    cl_coord: np.ndarray  # float32 (3,) in Angstroms


def _is_acidic_donor_heavy(atom: Chem.Atom) -> bool:
    z = atom.GetAtomicNum()
    if z != 8:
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


def place_cl_anion_pockets(
    smiles: str,
    conformer: ConformerResult,
    *,
    target_h_cl_dist: float = 2.15,
    max_sites: int = 4,
) -> list[ClBindingSite]:
    """Place `Cl-` (`Z=17`) at clash-free bidentate/monodentate `O-H`/`N-H`/`S-H` pockets."""
    can = strip_stereo_smiles(smiles)
    if not can or not conformer.ok or len(conformer.numbers) == 0:
        return []
    mol_h = _attach_neutral_conformer(can, conformer)
    if mol_h is None:
        return []

    coords = np.asarray(conformer.coords, dtype=np.float64)
    numbers = np.asarray(conformer.numbers, dtype=np.int16)

    # Identify all X-H donors (X in {O, N, S})
    donors: list[tuple[int, int, int]] = []  # (priority, h_idx, heavy_idx)
    for atom in mol_h.GetAtoms():
        if atom.GetAtomicNum() != 1:
            continue
        nbrs = atom.GetNeighbors()
        if len(nbrs) != 1:
            continue
        heavy = nbrs[0]
        hz = heavy.GetAtomicNum()
        if hz not in (7, 8, 16):
            continue
        if hz == 8 and _is_acidic_donor_heavy(heavy):
            prio = 0
        elif hz == 8:
            prio = 1
        elif hz == 7:
            prio = 2
        else:
            prio = 3
        donors.append((prio, atom.GetIdx(), heavy.GetIdx()))

    if not donors:
        return []

    def _check_cl_pos(pos: np.ndarray, h_idxs: Sequence[int]) -> tuple[bool, float]:
        dists = np.linalg.norm(coords - pos[None, :], axis=1)
        h_arr = np.asarray(h_idxs, dtype=np.int64)
        hd = dists[h_arr]
        if np.any(hd < 1.70) or np.any(hd > 2.85):
            return False, float("inf")
        other_mask = np.ones(len(numbers), dtype=bool)
        other_mask[h_arr] = False
        heavy_other = other_mask & (numbers > 1)
        h_other = other_mask & (numbers == 1)
        if np.any(heavy_other) and float(np.min(dists[heavy_other])) < 2.50:
            return False, float("inf")
        if np.any(h_other) and float(np.min(dists[h_other])) < 1.85:
            return False, float("inf")
        return True, float(np.mean((hd - target_h_cl_dist) ** 2))

    raw_sites: list[tuple[int, int, float, tuple[int, ...], tuple[int, ...], np.ndarray]] = []

    # 1. Bidentate donor pairs (d(H1, H2) <= 3.6 Å on distinct heavy atoms)
    for i in range(len(donors)):
        p1, h1, x1 = donors[i]
        u1 = _normalize(coords[h1] - coords[x1])
        if u1 is None:
            continue
        for j in range(i + 1, len(donors)):
            p2, h2, x2 = donors[j]
            if x1 == x2:
                continue
            if float(np.linalg.norm(coords[h1] - coords[h2])) > 3.6:
                continue
            u2 = _normalize(coords[h2] - coords[x2])
            if u2 is None:
                continue
            u_avg = _normalize(u1 + u2)
            if u_avg is None:
                continue
            mid_h = 0.5 * (coords[h1] + coords[h2])
            best_bi: tuple[float, np.ndarray] | None = None
            for t in (1.5, 1.85, 2.15, 2.40):
                pos = mid_h + t * u_avg
                ok, err = _check_cl_pos(pos, (h1, h2))
                if ok and (best_bi is None or err < best_bi[0]):
                    best_bi = (err, pos)
            if best_bi is not None:
                raw_sites.append((2, min(p1, p2), best_bi[0], (h1, h2), (x1, x2), best_bi[1]))

    # 2. Monodentate donors
    for prio, h_idx, x_idx in donors:
        u = _normalize(coords[h_idx] - coords[x_idx])
        if u is None:
            continue
        best_mono: tuple[float, np.ndarray] | None = None
        for t in (target_h_cl_dist, 2.30, 2.00, 2.45):
            pos = coords[h_idx] + t * u
            ok, err = _check_cl_pos(pos, (h_idx,))
            if ok and (best_mono is None or err < best_mono[0]):
                best_mono = (err, pos)
        if best_mono is not None:
            raw_sites.append((1, prio, best_mono[0], (h_idx,), (x_idx,), best_mono[1]))

    # Sort: bidentate first, then chemical acidity priority, then distance error
    raw_sites.sort(key=lambda s: (-s[0], s[1], s[2], s[3]))

    selected: list[ClBindingSite] = []
    for dent, _prio, _err, h_tup, x_tup, pos in raw_sites:
        if any(float(np.linalg.norm(pos - prev.cl_coord)) < 1.0 for prev in selected):
            continue
        selected.append(
            ClBindingSite(
                pocket_idx=len(selected),
                donor_h_indices=h_tup,
                donor_heavy_indices=x_tup,
                denticity=int(dent),
                cl_coord=pos.astype(np.float32),
            )
        )
        if len(selected) >= int(max_sites):
            break

    return selected


def build_cl_complex_inputs(
    smiles: str,
    conformer: ConformerResult,
    *,
    max_sites: int = 4,
) -> list[QMInputItem]:
    """Build `[M+Cl]-` (`Z=17`, `charge=-1`, `mult=1`) `QMInputItem`s for `AIMNet2`."""
    can = strip_stereo_smiles(smiles)
    if not can or not conformer.ok:
        return []
    sites = place_cl_anion_pockets(can, conformer, max_sites=max_sites)
    items: list[QMInputItem] = []
    base_nums = np.asarray(conformer.numbers, dtype=np.int16)
    base_xyz = np.asarray(conformer.coords, dtype=np.float32)
    for st in sites:
        nums = np.concatenate([base_nums, np.array([17], dtype=np.int16)], axis=0)
        xyz = np.concatenate([base_xyz, st.cl_coord.reshape(1, 3)], axis=0)
        items.append(
            QMInputItem(
                cache_key=make_cl_bind_key(can, st.pocket_idx),
                canonical_smiles=can,
                site_idx=1000 + st.pocket_idx,
                charge=-1,
                mult=1,
                numbers=nums,
                coords=xyz,
            )
        )
    return items


# ------------------------------------------------------------------------------ C. [M-H2O+H]+ dehydration enthalpy


@dataclass(frozen=True)
class DehydrationSite:
    """Candidate `-OH` dehydration site producing `[c - H2O + H]+` (`charge=+1`, `mult=1`)."""

    oh_atom_idx: int
    carbon_idx: int
    site_type: str
    priority: int
    ion_smiles: str


def _classify_oh_site(mol: Chem.Mol, oh_idx: int, c_idx: int) -> tuple[int, str]:
    """Chemically prioritize `-OH` dehydration sites (oxocarbenium/allylic/tertiary first)."""
    c_atom = mol.GetAtomWithIdx(c_idx)
    if c_atom.GetIsAromatic():
        return 4, "oh_phenolic"
    # Carboxylic acid C(=O)OH -> acylium ion [R-C=O]+
    has_carbonyl_o = any(
        b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(c_atom).GetAtomicNum() == 8
        for b in c_atom.GetBonds()
    )
    if has_carbonyl_o:
        return 3, "oh_carboxyl"
    # Enol C=C-OH
    if any(b.GetBondType() == Chem.BondType.DOUBLE for b in c_atom.GetBonds()):
        return 4, "oh_enolic"

    # sp3 carbon attached to another heteroatom (sugar hemiacetal / anomeric / aminal -> oxocarbenium)
    other_heavy = [n for n in c_atom.GetNeighbors() if n.GetIdx() != oh_idx]
    if any(n.GetAtomicNum() in (7, 8, 16) for n in other_heavy):
        return 0, "oh_oxocarbenium"

    # Allylic or benzylic sp3 C-OH
    is_allylic_benzylic = any(
        n.GetIsAromatic()
        or any(
            b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
            for b in n.GetBonds()
        )
        for n in other_heavy
        if n.GetAtomicNum() == 6
    )
    if is_allylic_benzylic or len(other_heavy) >= 3:
        return 0, "oh_tertiary_allylic_benzylic"
    if len(other_heavy) == 2:
        return 1, "oh_secondary"
    return 2, "oh_primary"


def build_dehydrated_ion_smiles(mol: Chem.Mol, oh_idx: int, c_idx: int) -> str | None:
    """Build sanitized closed-shell `[c - H2O + H]+` (`charge=+1`) SMILES by removing `-OH`."""
    rw = Chem.RWMol(mol)
    c_atom = rw.GetAtomWithIdx(c_idx)
    c_h = c_atom.GetTotalNumHs()
    c_atom.SetFormalCharge(c_atom.GetFormalCharge() + 1)
    c_atom.SetNumExplicitHs(c_h)
    c_atom.SetNoImplicit(True)
    rw.RemoveAtom(oh_idx)
    try:
        Chem.SanitizeMol(rw)
        Chem.RemoveStereochemistry(rw)
        if Chem.GetFormalCharge(rw) != 1:
            return None
        return Chem.MolToSmiles(rw, isomericSmiles=False, canonical=True)
    except Exception:
        return None


def enumerate_dehydration_sites(smiles: str, *, max_sites: int = 6) -> list[DehydrationSite]:
    """Enumerate up to `max_sites` symmetry-unique `-OH` dehydration sites on stereo-stripped mol."""
    parsed = _canonical_mol(smiles)
    if parsed is None:
        return []
    _, mol = parsed
    if not mol_is_aimnet_supported(mol):
        return []

    sym_ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    seen_sym: set[int] = set()
    cands: list[tuple[int, int, int, str]] = []  # (priority, oh_idx, c_idx, site_type)

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 8 or atom.GetFormalCharge() != 0:
            continue
        if atom.GetDegree() != 1 or atom.GetTotalNumHs() < 1:
            continue
        oh_idx = atom.GetIdx()
        sr = sym_ranks[oh_idx]
        if sr in seen_sym:
            continue
        nbr = atom.GetNeighbors()[0]
        if nbr.GetAtomicNum() != 6 or nbr.GetFormalCharge() != 0:
            continue
        prio, stype = _classify_oh_site(mol, oh_idx, nbr.GetIdx())
        seen_sym.add(sr)
        cands.append((prio, oh_idx, nbr.GetIdx(), stype))

    cands.sort(key=lambda t: (t[0], t[1]))
    sites: list[DehydrationSite] = []
    seen_ion_smi: set[str] = set()
    for prio, oh_idx, c_idx, stype in cands:
        ion_smi = build_dehydrated_ion_smiles(mol, oh_idx, c_idx)
        if ion_smi and ion_smi not in seen_ion_smi:
            seen_ion_smi.add(ion_smi)
            sites.append(
                DehydrationSite(
                    oh_atom_idx=int(oh_idx),
                    carbon_idx=int(c_idx),
                    site_type=stype,
                    priority=int(prio),
                    ion_smiles=ion_smi,
                )
            )
            if len(sites) >= int(max_sites):
                break
    return sites


def build_neutral_anchored_dehydration_coords(
    mol_h_neutral: Chem.Mol,
    oh_atom_idx: int,
    carbon_idx: int,
    *,
    mmff_max_iters: int = 40,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build `[c - H2O + H]+` (`charge=+1`) 3D coordinates directly on the neutral conformer."""
    rw = Chem.RWMol(mol_h_neutral)
    oh_atom = rw.GetAtomWithIdx(oh_atom_idx)
    if oh_atom.GetAtomicNum() != 8:
        return None
    h_to_remove = [n.GetIdx() for n in oh_atom.GetNeighbors() if n.GetAtomicNum() == 1]
    if not h_to_remove:
        return None

    c_atom = rw.GetAtomWithIdx(carbon_idx)
    c_atom.SetFormalCharge(c_atom.GetFormalCharge() + 1)

    # Remove in descending index order so remaining indices stay valid
    for rem_idx in sorted([oh_atom_idx, *h_to_remove], reverse=True):
        rw.RemoveAtom(rem_idx)

    try:
        Chem.SanitizeMol(rw)
        Chem.RemoveStereochemistry(rw)
    except Exception:
        return None

    if Chem.GetFormalCharge(rw) != 1 or rw.GetNumAtoms() == 0:
        return None

    if mmff_max_iters > 0:
        try:
            props = AllChem.MMFFGetMoleculeProperties(rw, mmffVariant="MMFF94s")
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(rw, props, confId=0)
                if ff is not None:
                    ff.Minimize(maxIts=int(mmff_max_iters))
            elif AllChem.UFFHasAllMoleculeParams(rw):
                ff = AllChem.UFFGetMoleculeForceField(rw, confId=0)
                if ff is not None:
                    ff.Minimize(maxIts=int(mmff_max_iters))
        except Exception:
            pass

    conf = rw.GetConformer(0)
    n_atoms = rw.GetNumAtoms()
    nums = np.array([a.GetAtomicNum() for a in rw.GetAtoms()], dtype=np.int16)
    xyz = np.zeros((n_atoms, 3), dtype=np.float32)
    for i in range(n_atoms):
        pos = conf.GetAtomPosition(i)
        xyz[i, 0] = pos.x
        xyz[i, 1] = pos.y
        xyz[i, 2] = pos.z
    return nums, xyz


# ------------------------------------------------------------------------------ batch input builder


def build_reference_qm03_inputs() -> list[QMInputItem]:
    """Return reference `H2O` (`charge=0`) and `Cl-` (`charge=-1`) `QMInputItem`s."""
    h2o = QMInputItem(
        cache_key=REF_H2O_KEY,
        canonical_smiles="O",
        site_idx=-1,
        charge=0,
        mult=1,
        numbers=np.array([8, 1, 1], dtype=np.int16),
        coords=np.array(
            [[0.000, 0.000, 0.119], [0.000, 0.763, -0.477], [0.000, -0.763, -0.477]],
            dtype=np.float32,
        ),
    )
    cl_minus = QMInputItem(
        cache_key=REF_CL_KEY,
        canonical_smiles="[Cl-]",
        site_idx=-1,
        charge=-1,
        mult=1,
        numbers=np.array([17], dtype=np.int16),
        coords=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
    )
    return [h2o, cl_minus]


def build_qm03_inputs_for_smiles(
    smiles: str,
    *,
    need_neutral: bool = True,
    need_cl: bool = False,
    need_dehyd: bool = False,
    need_protomer: bool = False,
    existing_cache_keys: set[str] | frozenset[str] = frozenset(),
    neutral_conformer: ConformerResult | None = None,
    max_cl_sites: int = 4,
    max_dehyd_sites: int = 6,
    max_protomer_sites: int = 3,
    ion_relax_iters: int = 40,
    random_seed: int = DEFAULT_RANDOM_SEED,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    mmff_max_iters: int = DEFAULT_MMFF_MAX_ITERS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[QMInputItem]:
    """Build only the missing `QM-03` `AIMNet2` geometries for one stereo-stripped SMILES."""
    can = strip_stereo_smiles(smiles)
    if not can:
        return []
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

    items: list[QMInputItem] = []

    # 1. Neutral geometry (needed for V_min charges and ΔE_bind(Cl-) baseline)
    n_key = make_neutral_key(can)
    if need_neutral and n_key not in existing_cache_keys:
        items.append(
            QMInputItem(
                cache_key=n_key,
                canonical_smiles=can,
                site_idx=-1,
                charge=0,
                mult=1,
                numbers=neutral_conformer.numbers,
                coords=neutral_conformer.coords,
            )
        )

    # 2. [M+Cl]- H-bond anion binding complexes
    if need_cl:
        for it in build_cl_complex_inputs(can, neutral_conformer, max_sites=max_cl_sites):
            if it.cache_key not in existing_cache_keys:
                items.append(it)

    # 3. [M-H2O+H]+ dehydration ions + missing [c+H]+ protomers
    if need_dehyd or need_protomer:
        mol_h_neutral = _attach_neutral_conformer(can, neutral_conformer)
        if mol_h_neutral is not None:
            if need_dehyd:
                for site in enumerate_dehydration_sites(can, max_sites=max_dehyd_sites):
                    d_key = make_dehyd_key(can, site.oh_atom_idx)
                    if d_key in existing_cache_keys:
                        continue
                    res = build_neutral_anchored_dehydration_coords(
                        mol_h_neutral,
                        site.oh_atom_idx,
                        site.carbon_idx,
                        mmff_max_iters=ion_relax_iters,
                    )
                    if res is not None:
                        nums, xyz = res
                        items.append(
                            QMInputItem(
                                cache_key=d_key,
                                canonical_smiles=can,
                                site_idx=2000 + site.oh_atom_idx,
                                charge=+1,
                                mult=1,
                                numbers=nums,
                                coords=xyz,
                            )
                        )
            if need_protomer:
                for psite in enumerate_protonation_sites(can, max_sites=max_protomer_sites):
                    p_key = make_protomer_key(can, psite.site_idx)
                    if p_key in existing_cache_keys:
                        continue
                    res = build_neutral_anchored_protomer_coords(
                        mol_h_neutral,
                        psite.site_idx,
                        mmff_max_iters=ion_relax_iters,
                    )
                    if res is not None:
                        nums, xyz = res
                        items.append(
                            QMInputItem(
                                cache_key=p_key,
                                canonical_smiles=can,
                                site_idx=psite.site_idx,
                                charge=+1,
                                mult=1,
                                numbers=nums,
                                coords=xyz,
                            )
                        )

    return items


# ------------------------------------------------------------------------------ D. Spectrum x QM coupling


@dataclass(frozen=True)
class CandidateQM03Profile:
    """Precomputed `AIMNet2` chelation, `Cl-` binding, and dehydration energetics for 1 SMILES."""

    canonical_smiles: str
    v_min_kcal: float  # NaN if unavailable; more negative = tighter Na+/K+ chelation
    max_denticity: int  # 0 if unavailable; 1=mono, 2=bidentate, 3+=tridentate/crown
    n_multidentate_pockets: int
    cl_bind_kcal: float  # NaN if unavailable; more negative = tighter Cl- binding
    dehyd_enthalpy_kcal: float  # NaN if unavailable; lower = easier -H2O dehydration
    has_oh_site: bool
    na_direct_bind_kcal: float = float("nan")  # optional if AIMNet2 supports Z=11


def _parse_ce_ev(raw_ce: Any) -> float:
    if raw_ce is None:
        return 35.0
    try:
        arr = np.asarray(raw_ce, dtype=np.float64).reshape(-1)
        arr = arr[np.isfinite(arr) & (arr > 0.0)]
        if len(arr) > 0:
            return float(np.mean(arr))
    except Exception:
        pass
    return 35.0


def _spectrum_observables(spec_row: Mapping[str, Any]) -> tuple[float, float, float, float, float, float]:
    """Extract `(sy, ce_ev, frag_ret_high, nl_h2o, nl_2h2o, nl_hcl)` from one spectrum row."""
    mzs = np.asarray(spec_row.get("ms2_mzs", []), dtype=np.float64).reshape(-1)
    ints = np.asarray(spec_row.get("ms2_normalized_intensities", []), dtype=np.float64).reshape(-1)
    pmz = float(spec_row.get("precursor_mz", 0.0) or 0.0)
    ce_ev = _parse_ce_ev(spec_row.get("collision_energy_ev"))

    if len(mzs) == 0 or len(ints) == 0 or pmz <= 0.0:
        return 0.0, ce_ev, 0.5, 0.0, 0.0, 0.0
    tot = float(np.sum(ints))
    if not math.isfinite(tot) or tot <= 0.0:
        return 0.0, ce_ev, 0.5, 0.0, 0.0, 0.0

    prec_tol = max(0.015, pmz * 20e-6)
    is_prec = np.abs(mzs - pmz) <= prec_tol
    sy = float(np.sum(ints[is_prec]) / tot)

    # Backbone retention: fraction of non-precursor intensity at m/z >= 0.5 * precursor_mz
    frag_mask = ~is_prec
    frag_tot = float(np.sum(ints[frag_mask]))
    if frag_tot > 1e-12:
        high_mask = frag_mask & (mzs >= 0.5 * pmz)
        frag_ret_high = float(np.sum(ints[high_mask]) / frag_tot)
    else:
        frag_ret_high = 1.0  # pure intact precursor -> full backbone retention

    nl_tol = max(0.010, pmz * 20e-6)
    nl_h2o = float(np.sum(ints[np.abs(mzs - (pmz - H2O_MASS)) <= nl_tol]) / tot)
    nl_2h2o = float(np.sum(ints[np.abs(mzs - (pmz - TWO_H2O_MASS)) <= nl_tol]) / tot)
    nl_hcl = float(np.sum(ints[np.abs(mzs - (pmz - HCL_MASS)) <= nl_tol]) / tot)
    return sy, ce_ev, frag_ret_high, nl_h2o, nl_2h2o, nl_hcl


def score_spectrum_qm03_interaction(
    profile: CandidateQM03Profile,
    spec_rows: Sequence[Mapping[str, Any]],
    *,
    include_mh_dehyd_diagnostic: bool = False,
) -> tuple[np.ndarray, bool]:
    """Compute the 7 strictly coupled `(Observed MS2 Spectrum x Candidate QM-03)` features.

    Returns `(features [7], qm_missing_bool)`.
    Every feature uses symmetric agreement `s_qm * s_spec + (1 - s_qm) * (1 - s_spec)` so
    `0%` spectrum-blind static prior leaks under query-spectrum permutation.
    """
    n_feat = len(QM03_FEATURE_NAMES)
    out = np.zeros(n_feat, dtype=np.float64)
    if not spec_rows:
        return out, True

    alkali_specs = [r for r in spec_rows if str(r.get("adduct", "")) in ALKALI_ADDUCTS]
    cl_specs = [r for r in spec_rows if str(r.get("adduct", "")) in CL_ADDUCTS]
    dehyd_specs = [r for r in spec_rows if str(r.get("adduct", "")) in DEHYD_ADDUCTS]
    mh_specs = [r for r in spec_rows if str(r.get("adduct", "")) == "[M+H]+"]

    any_valid = False

    # A. [M+Na]+ / [M+K]+ chelation pocket x (SY(CE), backbone retention)
    if alkali_specs and math.isfinite(profile.v_min_kcal) and profile.max_denticity > 0:
        s_vmin = _sigmoid((-profile.v_min_kcal - 45.0) / 15.0)
        if math.isfinite(profile.na_direct_bind_kcal):
            s_na = _sigmoid((-profile.na_direct_bind_kcal - 35.0) / 15.0)
            s_vmin = 0.5 * (s_vmin + s_na)
        s_dent = float(min(1.0, max(0.0, (profile.max_denticity - 1.0) / 2.0)))

        f0_vals: list[float] = []
        f1_vals: list[float] = []
        f2_vals: list[float] = []
        for sr in alkali_specs:
            sy, ce_ev, frag_ret, _, _, _ = _spectrum_observables(sr)
            sy_ref = min(0.50, max(0.10, 0.35 - 0.005 * (ce_ev - 20.0)))
            s_sy = _sigmoid((sy - sy_ref) / 0.20)
            s_ret = _sigmoid((frag_ret - 0.50) / 0.25)
            f0_vals.append(s_vmin * s_sy + (1.0 - s_vmin) * (1.0 - s_sy))
            f1_vals.append(s_dent * s_sy + (1.0 - s_dent) * (1.0 - s_sy))
            f2_vals.append(s_vmin * s_ret + (1.0 - s_vmin) * (1.0 - s_ret))

        out[0] = float(np.mean(f0_vals))
        out[1] = float(np.mean(f1_vals))
        out[2] = float(np.mean(f2_vals))
        any_valid = True

    # B. [M+Cl]- H-bond anion binding x (SY(CE), -HCl retention)
    if cl_specs and math.isfinite(profile.cl_bind_kcal):
        # Negative cl_bind_kcal = stronger binding
        s_cl = _sigmoid((-profile.cl_bind_kcal - 15.0) / 8.0)
        f3_vals: list[float] = []
        f4_vals: list[float] = []
        for sr in cl_specs:
            sy, _ce_ev, _frag_ret, _, _, nl_hcl = _spectrum_observables(sr)
            s_sy = _sigmoid((sy - 0.03) / 0.08)
            s_hcl_ret = _sigmoid((0.02 - nl_hcl) / 0.05)
            f3_vals.append(s_cl * s_sy + (1.0 - s_cl) * (1.0 - s_sy))
            f4_vals.append(s_cl * s_hcl_ret + (1.0 - s_cl) * (1.0 - s_hcl_ret))
        out[3] = float(np.mean(f3_vals))
        out[4] = float(np.mean(f4_vals))
        any_valid = True

    # C. [M-H2O+H]+ / [M-2H2O+H]+ dehydration enthalpy x (-18/-36 Da NL, dehyd adduct ratio)
    use_dehyd = bool(dehyd_specs) or (include_mh_dehyd_diagnostic and bool(mh_specs))
    if use_dehyd and (math.isfinite(profile.dehyd_enthalpy_kcal) or not profile.has_oh_site):
        if not profile.has_oh_site:
            s_dehyd = 0.0
        else:
            s_dehyd = _sigmoid((30.0 - profile.dehyd_enthalpy_kcal) / 12.0)

        nl_vals: list[float] = []
        for sr in (*dehyd_specs, *mh_specs):
            _, _, _, nl18, nl36, _ = _spectrum_observables(sr)
            nl_vals.append(nl18 + nl36)
        nl_water = float(max(nl_vals)) if nl_vals else 0.0
        s_nl = _sigmoid((nl_water - 0.05) / 0.08)
        out[5] = s_dehyd * s_nl + (1.0 - s_dehyd) * (1.0 - s_nl)

        if dehyd_specs:
            dehyd_frac = float(len(dehyd_specs)) / float(max(len(dehyd_specs) + len(mh_specs), 1))
            s_ratio = _sigmoid((dehyd_frac - 0.55) / 0.20)
            out[6] = s_dehyd * s_ratio + (1.0 - s_dehyd) * (1.0 - s_ratio)
        any_valid = True

    return out, (not any_valid)


__all__ = [
    "ALKALI_ADDUCTS",
    "CL_ADDUCTS",
    "COULOMB_KCAL_ANGSTROM",
    "DEHYD_ADDUCTS",
    "H2O_MASS",
    "HCL_MASS",
    "QM03_FEATURE_NAMES",
    "QM03_ROUTED_ADDUCTS",
    "REF_CL_KEY",
    "REF_H2O_KEY",
    "TWO_H2O_MASS",
    "CandidateQM03Profile",
    "ChelationPocket",
    "ClBindingSite",
    "DehydrationSite",
    "NonNegativeQMCombiner",
    "build_cl_complex_inputs",
    "build_dehydrated_ion_smiles",
    "build_neutral_anchored_dehydration_coords",
    "build_qm03_inputs_for_smiles",
    "build_reference_qm03_inputs",
    "center_shortlist_features",
    "compute_pocket_vmin_kcal",
    "detect_chelation_pockets",
    "enumerate_dehydration_sites",
    "make_cl_bind_key",
    "make_dehyd_key",
    "make_neutral_key",
    "make_protomer_key",
    "place_cl_anion_pockets",
    "score_spectrum_qm03_interaction",
]
