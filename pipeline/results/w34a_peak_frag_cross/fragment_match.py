"""Stereo-free exact 0.0001 Da 1-cut/2-cut fragment graph & bidirectional peak matcher for Wave 34A (`PeakFragCross`).

Design invariants:
  1. Pure-RDKit, zero `_fast_chem_native` dependency, zero pickle (`allow_pickle=False`).
  2. Idempotent stereo-stripping (`FG3.strip_stereo`) guarantees exact bit-for-bit
     stereochemistry invariance (`P3 stereo == 0.0`).
  3. Exact `0.0001 Da` adduct-aware matching across all 10 competition adducts + `unknown`
     (`6` chemistry-checked carriers x `5` H-shifts = `30` ion slots/frag + `5` direct
     complementary neutral-loss slots/frag + precursor ion consistency).
  4. Strict zero-peak blindness: when `q_mask.sum() == 0`, ALL returned match annotation
     tensors (`atom_match`, `bond_match`, `peak_match`, `pa_bias_feat`, `glob_match`) are
     identically `0.0`!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from pipeline.fiora_g3 import chemistry as FG3

MAX_ATOMS = 128
MAX_BONDS = 160
MAX_FRAGS = 192
MAX_PEAKS = 64

ATOM_MATCH_DIM = 16
BOND_MATCH_DIM = 10
PEAK_MATCH_DIM = 18
PA_BIAS_DIM = 3
GLOB_MATCH_DIM = 28


@dataclass(slots=True)
class CompactFragGraph:
    """Compact stereo-free 1-cut/2-cut + 36 parent-loss molecular graph (`<= 192` frags)."""

    canonical_smiles: str
    n_atoms: int
    n_bonds: int
    n_frags: int
    mol_mass: float
    atom_cat: np.ndarray      # [n_atoms, 9] uint8
    atom_cont: np.ndarray     # [n_atoms, 10] float32
    bond_u: np.ndarray        # [n_bonds] uint8
    bond_v: np.ndarray        # [n_bonds] uint8
    bond_cat: np.ndarray      # [n_bonds, 7] uint8
    frag_type: np.ndarray     # [n_frags] uint8 (0=1cut, 1=2ring, 2=2acyc, 3=parent_loss)
    frag_mask_lo: np.ndarray  # [n_frags] uint64 (atoms 0..63)
    frag_mask_hi: np.ndarray  # [n_frags] uint64 (atoms 64..127)
    frag_cut_b1: np.ndarray   # [n_frags] int16
    frag_cut_b2: np.ndarray   # [n_frags] int16
    frag_mass: np.ndarray     # [n_frags] float32
    frag_elem: np.ndarray     # [n_frags, 8] uint8


def featurize_compact_graph(smiles: str, *, max_frags: int = MAX_FRAGS) -> CompactFragGraph | None:
    """Build a 100% stereo-free 1-cut/2-cut + parent-loss `CompactFragGraph` (pure RDKit)."""
    canon = FG3.strip_stereo(smiles)
    if canon is None:
        return None
    Chem = FG3._rdkit()
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    n_bonds = mol.GetNumBonds()
    if n < 2 or n > MAX_ATOMS or n_bonds > MAX_BONDS:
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
    atom_cont = np.zeros((n, FG3.ATOM_CONT_DIM), dtype=np.float32)
    atom_mass = np.zeros(n, dtype=np.float64)
    atom_elem = np.zeros((n, FG3.ELEM_DIM), dtype=np.int16)

    for i, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        deg = min(atom.GetDegree(), 6)
        nh = int(atom.GetTotalNumHs())
        fc = int(np.clip(atom.GetFormalCharge(), -2, 2)) + 2
        hyb = hyb_map.get(atom.GetHybridization(), 5)
        arom = 1 if atom.GetIsAromatic() else 0
        rsz = atom_ring_sizes[i]
        in_ring = 1 if rsz else 0
        atom_cat[i] = (
            FG3.ATOM_Z_TO_IDX.get(z, len(FG3.ATOM_Z_VOCAB)),
            deg,
            min(nh, 5),
            fc,
            hyb,
            arom,
            in_ring,
            FG3._min_ring_size_bucket(rsz),
            min(len(rsz), 3),
        )
        base_m = FG3.ATOMIC_MASS.get(z, float(pt.GetMostCommonIsotopeMass(z)))
        am = base_m + nh * FG3.H_MASS
        atom_mass[i] = am
        rset = set(rsz)
        atom_cont[i, 0] = am / 100.0
        atom_cont[i, 1] = FG3.PAULING_EN.get(z, 2.2) / 4.0
        atom_cont[i, 2] = float(atom.GetTotalValence()) / 6.0
        atom_cont[i, 3] = float(nh) / 4.0
        atom_cont[i, 4] = float(atom.GetImplicitValence()) / 6.0
        atom_cont[i, 5] = 1.0 if 3 in rset else 0.0
        atom_cont[i, 6] = 1.0 if 4 in rset else 0.0
        atom_cont[i, 7] = 1.0 if 5 in rset else 0.0
        atom_cont[i, 8] = 1.0 if 6 in rset else 0.0
        atom_cont[i, 9] = 1.0 if 7 in rset else 0.0
        atom_elem[i, FG3._elem_slot(z)] += 1
        atom_elem[i, 1] += nh

    mol_mass = float(atom_mass.sum())
    mol_elem_i = atom_elem.sum(axis=0)

    bond_ring_sizes: list[list[int]] = [[] for _ in range(n_bonds)]
    for ring in bond_rings:
        rlen = len(ring)
        for bidx in ring:
            bond_ring_sizes[bidx].append(rlen)

    bond_u = np.zeros(n_bonds, dtype=np.uint8)
    bond_v = np.zeros(n_bonds, dtype=np.uint8)
    bond_cat = np.zeros((n_bonds, 7), dtype=np.uint8)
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
            FG3._is_rotatable_bond(mol, b, in_r),
            FG3._min_ring_size_bucket(rsz),
            min(len(rsz), 3),
            FG3._bond_chem_motif(mol, b),
        )

    full_mask = (1 << n) - 1
    seen_masks: set[int] = {full_mask}
    frags: list[tuple[int, int, int, int, float, np.ndarray]] = []

    def _mass_elem_from_mask(mask: int) -> tuple[float, np.ndarray]:
        sm = 0.0
        el = np.zeros(FG3.ELEM_DIM, dtype=np.int16)
        t = mask
        while t:
            lsb = t & -t
            idx = lsb.bit_length() - 1
            sm += atom_mass[idx]
            el += atom_elem[idx]
            t ^= lsb
        return sm, np.clip(el, 0, 255).astype(np.uint8)

    # Reserve chemistry-valid parent neutral losses upfront
    valid_losses: list[tuple[int, int, int, int, float, np.ndarray]] = []
    for _name, lmass, req in FG3.SMALL_NEUTRAL_LOSSES:
        if mol_mass - lmass <= FG3.MIN_FRAG_MZ:
            continue
        if all(mol_elem_i[k] >= req[k] for k in range(FG3.ELEM_DIM)):
            rem = np.clip(mol_elem_i - np.array(req, dtype=np.int16), 0, 255).astype(np.uint8)
            valid_losses.append((3, full_mask, -1, -1, mol_mass - lmass, rem))
    cleave_budget = max(0, max_frags - len(valid_losses))

    # 1. 1-bond acyclic cleavages (both halves, heteroatom-prioritized)
    acyc_bonds = [bi for bi in range(n_bonds) if not bond_in_ring[bi]]
    acyc_bonds.sort(key=lambda bi: (0 if bond_is_hetero[bi] else 1, int(bond_u[bi]), int(bond_v[bi])))
    acyc_halves: list[tuple[int, int, int]] = []
    for bi in acyc_bonds:
        u = int(bond_u[bi])
        vis = 1 << u
        stack = [u]
        sm = 0.0
        el = np.zeros(FG3.ELEM_DIM, dtype=np.int16)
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
            frags.append((0, vis, bi, -1, sm, el_u8))
        if len(frags) < cleave_budget and comp not in seen_masks:
            seen_masks.add(comp)
            frags.append((0, comp, bi, -1, comp_sm, comp_el))

    # 2. 2-bond same-ring cleavages (Retro-Diels-Alder / cross-ring, rlen <= 14)
    ring_pairs: list[tuple[int, int, int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for rb in bond_rings:
        rlen = len(rb)
        if rlen > 14:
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
                ring_pairs.append((sz_pen * 6 + (2 - n_het) * 2 + (1 if n_arom == 2 else 0), rlen, pair[0], pair[1]))
    ring_pairs.sort()
    rem_after_1b = max(0, cleave_budget - len(frags))
    ring_cap = max(rem_after_1b - 48, int(0.55 * rem_after_1b))
    n_ring_added = 0
    for _prio, _rlen, b1, b2 in ring_pairs:
        if n_ring_added >= ring_cap or len(frags) >= cleave_budget:
            break
        u0 = int(bond_u[b1])
        vis = 1 << u0
        stack = [u0]
        sm = 0.0
        el = np.zeros(FG3.ELEM_DIM, dtype=np.int16)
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
            if n_ring_added < ring_cap and len(frags) < cleave_budget:
                seen_masks.add(m)
                frags.append((1, m, b1, b2, m_sm, m_el))
                n_ring_added += 1

    # 3. 2-bond acyclic cleavages (middle fragment between two acyclic bonds)
    for i in range(len(acyc_halves)):
        if len(frags) >= cleave_budget:
            break
        b1, m1a, m1b = acyc_halves[i]
        for j in range(i + 1, len(acyc_halves)):
            if len(frags) >= cleave_budget:
                break
            b2, m2a, m2b = acyc_halves[j]
            for ma, mb in ((m1a, m2a), (m1a, m2b), (m1b, m2a), (m1b, m2b)):
                inter = ma & mb
                if inter and inter != ma and inter != mb and inter not in seen_masks:
                    seen_masks.add(inter)
                    sm, el_u8 = _mass_elem_from_mask(inter)
                    frags.append((2, inter, b1, b2, sm, el_u8))
                    break

    frags.extend(valid_losses)
    frags = frags[:max_frags]
    nf = len(frags)

    frag_type = np.zeros(nf, dtype=np.uint8)
    frag_mask_lo = np.zeros(nf, dtype=np.uint64)
    frag_mask_hi = np.zeros(nf, dtype=np.uint64)
    frag_cut_b1 = np.full(nf, -1, dtype=np.int16)
    frag_cut_b2 = np.full(nf, -1, dtype=np.int16)
    frag_mass = np.zeros(nf, dtype=np.float32)
    frag_elem = np.zeros((nf, FG3.ELEM_DIM), dtype=np.uint8)
    u64_mask = (1 << 64) - 1
    for idx, (ft, m_int, b1, b2, fm, fe) in enumerate(frags):
        frag_type[idx] = ft
        frag_mask_lo[idx] = m_int & u64_mask
        frag_mask_hi[idx] = (m_int >> 64) & u64_mask
        frag_cut_b1[idx] = b1
        frag_cut_b2[idx] = b2
        frag_mass[idx] = fm
        frag_elem[idx] = fe

    return CompactFragGraph(
        canonical_smiles=canon,
        n_atoms=n,
        n_bonds=n_bonds,
        n_frags=nf,
        mol_mass=mol_mass,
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
        frag_mass=frag_mass,
        frag_elem=frag_elem,
    )


def unpack_frag_atom_mask(frag_mask_lo: np.ndarray, frag_mask_hi: np.ndarray, n_atoms: int) -> np.ndarray:
    """Unpack `(uint64 lo, uint64 hi)` bitmasks into `[n_frags, n_atoms]` float32 (`0.0`/`1.0`)."""
    nf = len(frag_mask_lo)
    out = np.zeros((nf, n_atoms), dtype=np.float32)
    n_lo = min(n_atoms, 64)
    if n_lo > 0:
        shifts_lo = np.arange(n_lo, dtype=np.uint64)
        out[:, :n_lo] = ((frag_mask_lo[:, None] >> shifts_lo[None, :]) & np.uint64(1)).astype(np.float32)
    if n_atoms > 64:
        n_hi = n_atoms - 64
        shifts_hi = np.arange(n_hi, dtype=np.uint64)
        out[:, 64:] = ((frag_mask_hi[:, None] >> shifts_hi[None, :]) & np.uint64(1)).astype(np.float32)
    return out


class CSRGraphStore:
    """Flat NumPy CSR store of `CompactFragGraph` objects for zero-overhead DataLoader slicing."""

    def __init__(self, graphs: Sequence[CompactFragGraph | None]) -> None:
        n_mols = len(graphs)
        self.n_mols = n_mols
        self.valid = np.zeros(n_mols, dtype=np.bool_)
        self.mol_mass = np.zeros(n_mols, dtype=np.float32)
        self.atom_ptr = np.zeros(n_mols + 1, dtype=np.int64)
        self.bond_ptr = np.zeros(n_mols + 1, dtype=np.int64)
        self.frag_ptr = np.zeros(n_mols + 1, dtype=np.int64)

        tot_a = tot_b = tot_f = 0
        for i, g in enumerate(graphs):
            if g is not None:
                self.valid[i] = True
                self.mol_mass[i] = float(g.mol_mass)
                tot_a += g.n_atoms
                tot_b += g.n_bonds
                tot_f += g.n_frags
            self.atom_ptr[i + 1] = tot_a
            self.bond_ptr[i + 1] = tot_b
            self.frag_ptr[i + 1] = tot_f

        self.atom_cat = np.zeros((tot_a, 9), dtype=np.uint8)
        self.atom_cont = np.zeros((tot_a, FG3.ATOM_CONT_DIM), dtype=np.float16)
        self.bond_u = np.zeros(tot_b, dtype=np.uint8)
        self.bond_v = np.zeros(tot_b, dtype=np.uint8)
        self.bond_cat = np.zeros((tot_b, 7), dtype=np.uint8)
        self.frag_type = np.zeros(tot_f, dtype=np.uint8)
        self.frag_mask_lo = np.zeros(tot_f, dtype=np.uint64)
        self.frag_mask_hi = np.zeros(tot_f, dtype=np.uint64)
        self.frag_cut_b1 = np.zeros(tot_f, dtype=np.int16)
        self.frag_cut_b2 = np.zeros(tot_f, dtype=np.int16)
        self.frag_mass = np.zeros(tot_f, dtype=np.float32)
        self.frag_elem = np.zeros((tot_f, FG3.ELEM_DIM), dtype=np.uint8)

        for i, g in enumerate(graphs):
            if g is None:
                continue
            a0, a1 = int(self.atom_ptr[i]), int(self.atom_ptr[i + 1])
            b0, b1 = int(self.bond_ptr[i]), int(self.bond_ptr[i + 1])
            f0, f1 = int(self.frag_ptr[i]), int(self.frag_ptr[i + 1])
            self.atom_cat[a0:a1] = g.atom_cat
            self.atom_cont[a0:a1] = g.atom_cont.astype(np.float16)
            self.bond_u[b0:b1] = g.bond_u
            self.bond_v[b0:b1] = g.bond_v
            self.bond_cat[b0:b1] = g.bond_cat
            self.frag_type[f0:f1] = g.frag_type
            self.frag_mask_lo[f0:f1] = g.frag_mask_lo
            self.frag_mask_hi[f0:f1] = g.frag_mask_hi
            self.frag_cut_b1[f0:f1] = g.frag_cut_b1
            self.frag_cut_b2[f0:f1] = g.frag_cut_b2
            self.frag_mass[f0:f1] = g.frag_mass
            self.frag_elem[f0:f1] = g.frag_elem

    def save_npz(self, path: Any) -> None:
        np.savez(
            path,
            valid=self.valid,
            mol_mass=self.mol_mass,
            atom_ptr=self.atom_ptr,
            bond_ptr=self.bond_ptr,
            frag_ptr=self.frag_ptr,
            atom_cat=self.atom_cat,
            atom_cont=self.atom_cont,
            bond_u=self.bond_u,
            bond_v=self.bond_v,
            bond_cat=self.bond_cat,
            frag_type=self.frag_type,
            frag_mask_lo=self.frag_mask_lo,
            frag_mask_hi=self.frag_mask_hi,
            frag_cut_b1=self.frag_cut_b1,
            frag_cut_b2=self.frag_cut_b2,
            frag_mass=self.frag_mass,
            frag_elem=self.frag_elem,
        )

    @classmethod
    def load_npz(cls, path: Any) -> "CSRGraphStore":
        obj = cls.__new__(cls)
        with np.load(path, allow_pickle=False) as z:
            obj.valid = z["valid"]
            obj.n_mols = int(len(obj.valid))
            obj.mol_mass = z["mol_mass"]
            obj.atom_ptr = z["atom_ptr"]
            obj.bond_ptr = z["bond_ptr"]
            obj.frag_ptr = z["frag_ptr"]
            obj.atom_cat = z["atom_cat"]
            obj.atom_cont = z["atom_cont"]
            obj.bond_u = z["bond_u"]
            obj.bond_v = z["bond_v"]
            obj.bond_cat = z["bond_cat"]
            obj.frag_type = z["frag_type"]
            obj.frag_mask_lo = z["frag_mask_lo"]
            obj.frag_mask_hi = z["frag_mask_hi"]
            obj.frag_cut_b1 = z["frag_cut_b1"]
            obj.frag_cut_b2 = z["frag_cut_b2"]
            obj.frag_mass = z["frag_mass"]
            obj.frag_elem = z["frag_elem"]
        return obj

    def collate_indices(self, indices: Sequence[int] | np.ndarray) -> dict[str, torch.Tensor]:
        """Collate a batch of molecule indices from CSR arrays into padded tensors."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        B = len(idx_arr)
        na = self.atom_ptr[idx_arr + 1] - self.atom_ptr[idx_arr]
        nb = self.bond_ptr[idx_arr + 1] - self.bond_ptr[idx_arr]
        nf = self.frag_ptr[idx_arr + 1] - self.frag_ptr[idx_arr]
        N = max(2, int(na.max()) if B else 2)
        E = max(1, int(nb.max()) if B else 1)
        F = max(1, int(nf.max()) if B else 1)

        atom_cat = np.zeros((B, N, 9), dtype=np.int64)
        atom_cont = np.zeros((B, N, FG3.ATOM_CONT_DIM), dtype=np.float32)
        atom_mask = np.zeros((B, N), dtype=np.bool_)
        bond_u = np.zeros((B, E), dtype=np.int64)
        bond_v = np.zeros((B, E), dtype=np.int64)
        bond_cat = np.zeros((B, E, 7), dtype=np.int64)
        bond_mask = np.zeros((B, E), dtype=np.bool_)
        frag_type = np.zeros((B, F), dtype=np.int64)
        frag_atom_mask = np.zeros((B, F, N), dtype=np.float32)
        frag_cut_b1 = np.full((B, F), -1, dtype=np.int64)
        frag_cut_b2 = np.full((B, F), -1, dtype=np.int64)
        frag_mass = np.zeros((B, F), dtype=np.float32)
        frag_elem = np.zeros((B, F, FG3.ELEM_DIM), dtype=np.uint8)
        frag_valid = np.zeros((B, F), dtype=np.bool_)
        mol_mass = np.zeros(B, dtype=np.float32)

        for bi, midx in enumerate(idx_arr):
            if midx < 0 or midx >= self.n_mols or not self.valid[midx]:
                continue
            a0, a1 = int(self.atom_ptr[midx]), int(self.atom_ptr[midx + 1])
            b0, b1 = int(self.bond_ptr[midx]), int(self.bond_ptr[midx + 1])
            f0, f1 = int(self.frag_ptr[midx]), int(self.frag_ptr[midx + 1])
            n_i, e_i, f_i = a1 - a0, b1 - b0, f1 - f0
            mol_mass[bi] = self.mol_mass[midx]
            if n_i > 0:
                atom_cat[bi, :n_i] = self.atom_cat[a0:a1]
                atom_cont[bi, :n_i] = self.atom_cont[a0:a1].astype(np.float32)
                atom_mask[bi, :n_i] = True
            if e_i > 0:
                bond_u[bi, :e_i] = self.bond_u[b0:b1]
                bond_v[bi, :e_i] = self.bond_v[b0:b1]
                bond_cat[bi, :e_i] = self.bond_cat[b0:b1]
                bond_mask[bi, :e_i] = True
            if f_i > 0:
                frag_type[bi, :f_i] = self.frag_type[f0:f1]
                frag_atom_mask[bi, :f_i, :n_i] = unpack_frag_atom_mask(
                    self.frag_mask_lo[f0:f1], self.frag_mask_hi[f0:f1], n_i
                )
                frag_cut_b1[bi, :f_i] = self.frag_cut_b1[f0:f1]
                frag_cut_b2[bi, :f_i] = self.frag_cut_b2[f0:f1]
                frag_mass[bi, :f_i] = self.frag_mass[f0:f1]
                frag_elem[bi, :f_i] = self.frag_elem[f0:f1]
                frag_valid[bi, :f_i] = True

        return {
            "mol_mass": torch.from_numpy(mol_mass),
            "atom_cat": torch.from_numpy(atom_cat),
            "atom_cont": torch.from_numpy(atom_cont),
            "atom_mask": torch.from_numpy(atom_mask),
            "bond_u": torch.from_numpy(bond_u),
            "bond_v": torch.from_numpy(bond_v),
            "bond_cat": torch.from_numpy(bond_cat),
            "bond_mask": torch.from_numpy(bond_mask),
            "frag_type": torch.from_numpy(frag_type),
            "frag_atom_mask": torch.from_numpy(frag_atom_mask),
            "frag_cut_b1": torch.from_numpy(frag_cut_b1),
            "frag_cut_b2": torch.from_numpy(frag_cut_b2),
            "frag_mass": torch.from_numpy(frag_mass),
            "frag_elem": torch.from_numpy(frag_elem),
            "frag_valid": torch.from_numpy(frag_valid),
        }


def collate_graphs(graphs: Sequence[CompactFragGraph | None]) -> dict[str, torch.Tensor]:
    """Convenience helper to collate a Python list of `CompactFragGraph` objects directly."""
    store = CSRGraphStore(graphs)
    return store.collate_indices(np.arange(len(graphs), dtype=np.int64))


def prepare_query_peaks(
    peak_mz: np.ndarray,
    peak_int: np.ndarray,
    *,
    max_peaks: int = MAX_PEAKS,
    min_mz: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize and sort top-`max_peaks` query peaks ascending by m/z (padding m/z = `1e9`)."""
    mz = np.asarray(peak_mz, dtype=np.float32).ravel()
    inten = np.asarray(peak_int, dtype=np.float32).ravel()
    n = min(len(mz), len(inten))
    out_mz = np.full(max_peaks, 1e9, dtype=np.float32)
    out_int = np.zeros(max_peaks, dtype=np.float32)
    out_mask = np.zeros(max_peaks, dtype=np.bool_)
    if n == 0:
        return out_mz, out_int, out_mask
    mz, inten = mz[:n], inten[:n]
    keep = np.isfinite(mz) & np.isfinite(inten) & (mz >= min_mz) & (inten > 0.0)
    mz, inten = mz[keep], inten[keep]
    if len(mz) == 0:
        return out_mz, out_int, out_mask
    mx = float(inten.max())
    if mx <= 0.0:
        return out_mz, out_int, out_mask
    inten = inten / mx
    if len(mz) > max_peaks:
        top_i = np.argpartition(inten, -max_peaks)[-max_peaks:]
        mz, inten = mz[top_i], inten[top_i]
    ord_i = np.argsort(mz, kind="mergesort")
    k = len(ord_i)
    out_mz[:k] = mz[ord_i]
    out_int[:k] = inten[ord_i]
    out_mask[:k] = True
    return out_mz, out_int, out_mask


class PeakFragmentMatcher(torch.nn.Module):
    """Differentiable-free, deterministic exact 0.0001 Da query-peak <-> fragment-graph annotator.

    Runs identically on CPU and GPU in pure PyTorch FP32 (buffers stored on module device).
    When `q_mask` has zero valid peaks for a sample `b`, EVERY output tensor for sample `b`
    is identically `0.0` (enforcing `P3 blind == 0.0` structurally!).
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("prec_offset", torch.tensor(FG3.ADDUCT_PREC_OFFSET, dtype=torch.float32), persistent=False)
        self.register_buffer("carrier_off", torch.tensor(FG3.ADDUCT_CARRIER_OFFSETS, dtype=torch.float32), persistent=False)
        self.register_buffer("carrier_req", torch.tensor(FG3.ADDUCT_CARRIER_REQ, dtype=torch.long), persistent=False)
        self.register_buffer("carrier_on_loss", torch.tensor(FG3.ADDUCT_CARRIER_ON_LOSS, dtype=torch.bool), persistent=False)
        self.register_buffer("h_shift_da", torch.tensor(FG3.H_SHIFT_DA, dtype=torch.float32), persistent=False)
        self.register_buffer("h_shift_cnt", torch.tensor(FG3.H_SHIFT_COUNTS, dtype=torch.long), persistent=False)
        self.register_buffer("req_h_used", torch.tensor(FG3.CARRIER_REQ_H_USED, dtype=torch.long), persistent=False)

    @torch.no_grad()
    def forward(
        self,
        *,
        mol_mass: torch.Tensor,        # [B] float32
        atom_mask: torch.Tensor,       # [B, N] bool
        bond_mask: torch.Tensor,       # [B, E] bool
        frag_type: torch.Tensor,       # [B, F] long (0=1cut, 1=2ring, 2=2acyc, 3=parent_loss)
        frag_atom_mask: torch.Tensor,  # [B, F, N] float32 (0/1)
        frag_cut_b1: torch.Tensor,     # [B, F] long (-1 if none)
        frag_cut_b2: torch.Tensor,     # [B, F] long (-1 if none)
        frag_mass: torch.Tensor,       # [B, F] float32
        frag_elem: torch.Tensor,       # [B, F, 8] uint8
        frag_valid: torch.Tensor,      # [B, F] bool
        adduct_id: torch.Tensor,       # [B] long (0..10)
        prec_mz: torch.Tensor,         # [B] float32
        q_mz: torch.Tensor,            # [B, P] float32 sorted ascending (pad=1e9)
        q_int: torch.Tensor,           # [B, P] float32 (max-normed in [0,1])
        q_mask: torch.Tensor,          # [B, P] bool
    ) -> dict[str, torch.Tensor]:
        # Force FP32 inside exact mass matching (never lose 0.0001 Da precision under BF16 AMP!)
        dev = q_mz.device
        B, F = frag_mass.shape
        N = atom_mask.shape[1]
        E = bond_mask.shape[1]
        P = q_mz.shape[1]

        mol_mass = mol_mass.float()
        frag_mass = frag_mass.float()
        prec_mz = prec_mz.float()
        q_mz = q_mz.float()
        q_int = q_int.float()
        q_mask_f = q_mask.float()
        has_peaks = (q_mask.sum(dim=1) > 0).float()  # [B]

        # Ensure padded q_mz is strictly >= 1e9 for safe searchsorted
        q_mz_safe = torch.where(q_mask, q_mz, torch.full_like(q_mz, 1e9))
        q_int_safe = q_int * q_mask_f
        q_int_sum = q_int_safe.sum(dim=1, keepdim=True).clamp(min=1e-9)
        q_int_frac = q_int_safe / q_int_sum  # [B, P] sum-normalized query intensity

        # ------------------------------------------------------------------ 1. Direct ion matching [B, F, 6, 5]
        aid = adduct_id.long().clamp(0, 10)
        c_off = self.carrier_off[aid]           # [B, 6]
        c_req = self.carrier_req[aid]           # [B, 6]
        c_on_loss = self.carrier_on_loss[aid]   # [B, 6]

        fe_c = frag_elem[:, :, 0:1]
        fe_h = frag_elem[:, :, 1:2]
        fe_o = frag_elem[:, :, 2:3]
        fe_n = frag_elem[:, :, 3:4]
        req = c_req[:, None, :]
        ok_c = (
            (req == 0)
            | ((req == 1) & (fe_o >= 1) & (fe_h >= 2))
            | ((req == 2) & (fe_c >= 1) & (fe_o >= 1))
            | ((req == 3) & (fe_o >= 2) & (fe_h >= 4))
            | ((req == 4) & (fe_c >= 1) & (fe_o >= 2))
            | ((req == 5) & (fe_c >= 1) & (fe_o >= 1) & (fe_h >= 4))
            | ((req == 6) & (fe_n >= 1) & (fe_h >= 3))
            | ((req == 7) & (fe_c >= 2) & (fe_h >= 4))
        )
        is_loss = (frag_type == 3)[:, :, None]
        ok_c = ok_c & (~is_loss | c_on_loss[:, None, :])

        h_used = self.req_h_used[c_req][:, None, :, None]
        h_rem = fe_h.long().unsqueeze(-1) - h_used + self.h_shift_cnt[None, None, None, :]
        slot_ok = frag_valid[:, :, None, None] & ok_c.unsqueeze(-1) & (h_rem >= 0)

        cand_mz = frag_mass[:, :, None, None] + c_off[:, None, :, None] + self.h_shift_da[None, None, None, :]
        slot_ok = slot_ok & (cand_mz >= 25.0) & (cand_mz <= prec_mz[:, None, None, None] + 2.5)

        cand_flat = cand_mz.reshape(B, F * 30)
        ok_flat = slot_ok.reshape(B, F * 30)

        idx = torch.searchsorted(q_mz_safe, cand_flat)
        idx_hi = idx.clamp(max=P - 1)
        idx_lo = (idx - 1).clamp(min=0)
        mz_hi = torch.gather(q_mz_safe, 1, idx_hi)
        mz_lo = torch.gather(q_mz_safe, 1, idx_lo)
        err_hi = torch.abs(cand_flat - mz_hi)
        err_lo = torch.abs(cand_flat - mz_lo)
        use_lo = err_lo <= err_hi
        best_p = torch.where(use_lo, idx_lo, idx_hi)         # [B, F*30]
        best_da = torch.where(use_lo, err_lo, err_hi)        # [B, F*30]
        best_qmz = torch.where(use_lo, mz_lo, mz_hi)         # [B, F*30]
        p_valid = ok_flat & torch.gather(q_mask, 1, best_p)
        ppm_flat = torch.where(p_valid, best_da / best_qmz.clamp(min=200.0) * 1e6, torch.full_like(best_da, 1e6))

        # Per-fragment best direct match across 30 slots [B, F]
        ppm_f30 = ppm_flat.view(B, F, 30)
        best_p_f30 = best_p.view(B, F, 30)
        best_da_f30 = best_da.view(B, F, 30)
        f_min_ppm, f_best_slot = ppm_f30.min(dim=2)          # [B, F]
        f_best_p = torch.gather(best_p_f30, 2, f_best_slot.unsqueeze(-1)).squeeze(-1)  # [B, F]
        f_best_int = torch.gather(q_int_frac, 1, f_best_p)   # [B, F]
        f_m5 = (f_min_ppm <= 5.0) & frag_valid
        f_m10 = (f_min_ppm <= 10.0) & frag_valid
        f_m20 = (f_min_ppm <= 20.0) & frag_valid
        # Multi-scale smooth match kernel in [0, 1]: exact 0 if > 25 ppm
        f_w20 = torch.where(f_m20, torch.exp(-0.5 * (f_min_ppm / 10.0) ** 2), torch.zeros_like(f_min_ppm))

        # ------------------------------------------------------------------ 2. Direct neutral-loss matching [B, F, 5]
        # nl_q = prec_mz - q_mz (descending as q_mz rises -> reverse valid slice by sorting ascending)
        nl_raw = torch.where(q_mask, (prec_mz[:, None] - q_mz_safe).clamp(min=-1e3), torch.full_like(q_mz_safe, 1e9))
        nl_sorted, nl_orig_idx = torch.sort(nl_raw, dim=1)   # [B, P] ascending
        nl_mask_sorted = torch.gather(q_mask, 1, nl_orig_idx) & (nl_sorted >= 10.0)

        cand_nl = frag_mass[:, :, None] + self.h_shift_da[None, None, :]  # [B, F, 5]
        nl_ok = frag_valid[:, :, None] & (frag_type != 3)[:, :, None] & (cand_nl >= 10.0) & (cand_nl <= prec_mz[:, None, None])
        cnl_flat = cand_nl.reshape(B, F * 5)
        nl_ok_flat = nl_ok.reshape(B, F * 5)

        nidx = torch.searchsorted(nl_sorted, cnl_flat)
        nidx_hi = nidx.clamp(max=P - 1)
        nidx_lo = (nidx - 1).clamp(min=0)
        nmz_hi = torch.gather(nl_sorted, 1, nidx_hi)
        nmz_lo = torch.gather(nl_sorted, 1, nidx_lo)
        nerr_hi = torch.abs(cnl_flat - nmz_hi)
        nerr_lo = torch.abs(cnl_flat - nmz_lo)
        n_use_lo = nerr_lo <= nerr_hi
        nbest_s = torch.where(n_use_lo, nidx_lo, nidx_hi)
        nbest_da = torch.where(n_use_lo, nerr_lo, nerr_hi)
        nbest_p = torch.gather(nl_orig_idx, 1, nbest_s)      # back into original q_mz index!
        nl_p_valid = nl_ok_flat & torch.gather(nl_mask_sorted, 1, nbest_s)
        nl_ppm_flat = torch.where(nl_p_valid, nbest_da / prec_mz[:, None].clamp(min=200.0) * 1e6, torch.full_like(nbest_da, 1e6))

        nl_ppm_f5 = nl_ppm_flat.view(B, F, 5)
        nl_min_ppm, nl_best_h = nl_ppm_f5.min(dim=2)         # [B, F]
        nl_best_p = torch.gather(nbest_p.view(B, F, 5), 2, nl_best_h.unsqueeze(-1)).squeeze(-1)
        nl_best_int = torch.gather(q_int_frac, 1, nl_best_p)
        nl_m20 = (nl_min_ppm <= 20.0) & frag_valid & (frag_type != 3)
        nl_w20 = torch.where(nl_m20, torch.exp(-0.5 * (nl_min_ppm / 10.0) ** 2), torch.zeros_like(nl_min_ppm))

        # ------------------------------------------------------------------ 3. Per-Peak Candidate Annotations [B, P, 18]
        def _scatter_peak_min_ppm(p_idx: torch.Tensor, ppm_val: torch.Tensor) -> torch.Tensor:
            out = torch.full((B, P), 1e6, dtype=torch.float32, device=dev)
            out.scatter_reduce_(1, p_idx, ppm_val, reduce="amin", include_self=True)
            return out

        def _scatter_peak_count(p_idx: torch.Tensor, m_bool: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((B, P), dtype=torch.float32, device=dev)
            out.scatter_add_(1, p_idx, m_bool.float())
            return out

        peak_min_ppm_all = _scatter_peak_min_ppm(best_p, ppm_flat)
        peak_min_da_all = torch.full((B, P), 1.0, dtype=torch.float32, device=dev)
        da_masked = torch.where(p_valid, best_da, torch.ones_like(best_da))
        peak_min_da_all.scatter_reduce_(1, best_p, da_masked, reduce="amin", include_self=True)

        # Fragment-type-specific peak min ppm (using per-fragment best match f_best_p)
        ft_0 = frag_type == 0  # 1-cut
        ft_1 = frag_type == 1  # 2-cut ring (RDA)
        ft_2 = frag_type == 2  # 2-cut acyclic
        ft_3 = frag_type == 3  # parent loss
        ppm_t0 = torch.where(ft_0 & frag_valid, f_min_ppm, torch.full_like(f_min_ppm, 1e6))
        ppm_t1 = torch.where(ft_1 & frag_valid, f_min_ppm, torch.full_like(f_min_ppm, 1e6))
        ppm_t2 = torch.where(ft_2 & frag_valid, f_min_ppm, torch.full_like(f_min_ppm, 1e6))
        ppm_t3 = torch.where(ft_3 & frag_valid, f_min_ppm, torch.full_like(f_min_ppm, 1e6))

        pk_ppm_t0 = _scatter_peak_min_ppm(f_best_p, ppm_t0)
        pk_ppm_t1 = _scatter_peak_min_ppm(f_best_p, ppm_t1)
        pk_ppm_t2 = _scatter_peak_min_ppm(f_best_p, ppm_t2)
        pk_ppm_t3 = _scatter_peak_min_ppm(f_best_p, ppm_t3)
        pk_ppm_nl = _scatter_peak_min_ppm(nbest_p, nl_ppm_flat)

        # Exact precursor ion match for each peak
        exp_prec_mz = mol_mass + self.prec_offset[aid]       # [B]
        pk_prec_ppm = torch.where(
            q_mask,
            torch.abs(q_mz_safe - exp_prec_mz[:, None]) / exp_prec_mz[:, None].clamp(min=200.0) * 1e6,
            torch.full_like(q_mz_safe, 1e6),
        )
        pk_is_prec = (pk_prec_ppm <= 20.0) & q_mask

        # Distinct fragments explaining each peak (at <= 20 ppm) -> specificity = 1 / sqrt(count)
        pk_n_frags = _scatter_peak_count(f_best_p, f_m20)
        pk_n_nl = _scatter_peak_count(nl_best_p, nl_m20)
        pk_spec = torch.where(pk_n_frags > 0.0, 1.0 / torch.sqrt(pk_n_frags.clamp(min=1.0)), torch.zeros_like(pk_n_frags))

        # Best carrier & |H-shift| on matched peaks
        slot_c = (torch.arange(30, device=dev) // 5)[None, None, :].expand(B, F, 30).reshape(B, F * 30)
        slot_h = torch.abs(self.h_shift_cnt[torch.arange(30, device=dev) % 5])[None, None, :].expand(B, F, 30).reshape(B, F * 30)
        prim_c_ppm = torch.where(p_valid & (slot_c == 0), ppm_flat, torch.full_like(ppm_flat, 1e6))
        zero_h_ppm = torch.where(p_valid & (slot_h == 0), ppm_flat, torch.full_like(ppm_flat, 1e6))
        pk_prim_c = (_scatter_peak_min_ppm(best_p, prim_c_ppm) <= 20.0) & q_mask
        pk_zero_h = (_scatter_peak_min_ppm(best_p, zero_h_ppm) <= 20.0) & q_mask

        pk_best_any_ppm = torch.minimum(torch.minimum(peak_min_ppm_all, pk_ppm_nl), pk_prec_ppm)
        pk_m5 = (pk_best_any_ppm <= 5.0) & q_mask
        pk_m10 = (pk_best_any_ppm <= 10.0) & q_mask
        pk_m20 = (pk_best_any_ppm <= 20.0) & q_mask
        pk_ppm_norm = torch.where(pk_m20, (pk_best_any_ppm / 20.0).clamp(0.0, 1.0), torch.ones_like(pk_best_any_ppm))
        pk_da_norm = torch.where(pk_m20, (peak_min_da_all / 0.02).clamp(0.0, 1.0), torch.ones_like(peak_min_da_all))

        # Mean fragment mass ratio explaining each peak
        f_mratio = (frag_mass / mol_mass[:, None].clamp(min=50.0)).clamp(0.0, 1.5)
        pk_mr_sum = torch.zeros((B, P), dtype=torch.float32, device=dev)
        pk_mr_sum.scatter_add_(1, f_best_p, f_mratio * f_m20.float())
        pk_mr_mean = pk_mr_sum / pk_n_frags.clamp(min=1.0)

        # Unexplained indicator
        pk_unexp = (~pk_m20) & q_mask

        peak_match = torch.stack(
            [
                pk_m5.float(),
                pk_m10.float(),
                pk_m20.float(),
                ((pk_ppm_t0 <= 20.0) & q_mask).float(),
                ((pk_ppm_t0 <= 10.0) & q_mask).float(),
                ((pk_ppm_t1 <= 20.0) & q_mask).float(),
                ((pk_ppm_t2 <= 20.0) & q_mask).float(),
                ((pk_ppm_t3 <= 20.0) & q_mask).float(),
                ((pk_ppm_nl <= 20.0) & q_mask).float(),
                pk_is_prec.float(),
                (1.0 - pk_ppm_norm) * pk_m20.float(),
                (1.0 - pk_da_norm) * pk_m20.float(),
                torch.log1p(pk_n_frags) / 4.0,
                pk_spec,
                torch.log1p(pk_n_nl) / 3.0,
                pk_prim_c.float(),
                pk_zero_h.float(),
                pk_unexp.float() * q_int_safe,  # major unexplained peak signal!
            ],
            dim=-1,
        ) * q_mask_f.unsqueeze(-1)  # [B, P, 18], exact 0.0 on padded / empty spectra!

        # ------------------------------------------------------------------ 4. Per-Atom Query-Peak Annotations [B, N, 16]
        # Specificity weight per matched fragment
        f_spec = torch.gather(pk_spec, 1, f_best_p) * f_m20.float()  # [B, F]
        f_w5_int = f_m5.float() * f_best_int
        f_w10_int = f_m10.float() * f_best_int
        f_w20_int = f_w20 * f_best_int
        f_spec_int = f_spec * f_best_int
        f_nl_int = nl_w20 * nl_best_int

        # Restrict atom attribution to real cleavage fragments (types 0,1,2) so parent_loss (full_mask) doesn't smear uniformly
        is_cleave = (frag_type != 3).float()
        M_cl = frag_atom_mask * is_cleave.unsqueeze(-1)              # [B, F, N]
        M_comp = (1.0 - frag_atom_mask) * is_cleave.unsqueeze(-1) * atom_mask.float().unsqueeze(1)
        M_t0 = frag_atom_mask * ft_0.float().unsqueeze(-1)
        M_t1 = frag_atom_mask * ft_1.float().unsqueeze(-1)
        M_t2 = frag_atom_mask * ft_2.float().unsqueeze(-1)

        def _sum_to_atoms(M: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.bmm(w.unsqueeze(1), M).squeeze(1)           # [B, N]

        def _max_to_atoms(M: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return (M * w.unsqueeze(-1)).amax(dim=1)                 # [B, N]

        a_sum_all = _sum_to_atoms(M_cl, f_w20_int)
        a_max_all = _max_to_atoms(M_cl, f_w20_int)
        a_sum_5 = _sum_to_atoms(M_cl, f_w5_int)
        a_sum_10 = _sum_to_atoms(M_cl, f_w10_int)
        a_sum_t0 = _sum_to_atoms(M_t0, f_w20_int)
        a_max_t0 = _max_to_atoms(M_t0, f_w20_int)
        a_sum_t1 = _sum_to_atoms(M_t1, f_w20_int)
        a_max_t1 = _max_to_atoms(M_t1, f_w20_int)
        a_sum_t2 = _sum_to_atoms(M_t2, f_w20_int)
        a_sum_spec = _sum_to_atoms(M_cl, f_spec_int)
        a_max_spec = _max_to_atoms(M_cl, f_spec_int)
        a_sum_nl = _sum_to_atoms(M_cl, f_nl_int)
        a_max_nl = _max_to_atoms(M_cl, f_nl_int)
        a_comp_lost = _sum_to_atoms(M_comp, f_w20_int)
        a_best_ppm_s = _max_to_atoms(M_cl, f_w20)
        a_ret_ratio = (a_sum_all - a_comp_lost) / (a_sum_all + a_comp_lost + 1e-4)

        atom_match = torch.stack(
            [
                torch.log1p(a_sum_all * 10.0),
                a_max_all,
                torch.log1p(a_sum_5 * 10.0),
                torch.log1p(a_sum_10 * 10.0),
                torch.log1p(a_sum_t0 * 10.0),
                a_max_t0,
                torch.log1p(a_sum_t1 * 10.0),
                a_max_t1,
                torch.log1p(a_sum_t2 * 10.0),
                torch.log1p(a_sum_spec * 10.0),
                a_max_spec,
                torch.log1p(a_sum_nl * 10.0),
                a_max_nl,
                torch.log1p(a_comp_lost * 10.0),
                a_best_ppm_s,
                a_ret_ratio,
            ],
            dim=-1,
        ) * (atom_mask.float() * has_peaks[:, None]).unsqueeze(-1)   # [B, N, 16]

        # ------------------------------------------------------------------ 5. Per-Bond Query-Peak Annotations [B, E, 10]
        def _scatter_bond_add(b_idx: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((B, E), dtype=torch.float32, device=dev)
            v_ok = (b_idx >= 0) & (b_idx < E)
            safe_b = b_idx.clamp(0, E - 1)
            out.scatter_add_(1, safe_b, val * v_ok.float())
            return out

        def _scatter_bond_max(b_idx: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((B, E), dtype=torch.float32, device=dev)
            v_ok = (b_idx >= 0) & (b_idx < E)
            safe_b = b_idx.clamp(0, E - 1)
            out.scatter_reduce_(1, safe_b, val * v_ok.float(), reduce="amax", include_self=True)
            return out

        b1, b2 = frag_cut_b1, frag_cut_b2
        b_t0_sum = _scatter_bond_add(b1, f_w20_int * ft_0.float())
        b_t0_cnt = _scatter_bond_add(b1, f_m20.float() * ft_0.float())  # >= 2 means BOTH halves of 1-cut matched!
        b_t0_both = (b_t0_cnt >= 1.5).float()
        b_t1_sum = _scatter_bond_add(b1, f_w20_int * ft_1.float()) + _scatter_bond_add(b2, f_w20_int * ft_1.float())
        b_t2_sum = _scatter_bond_add(b1, f_w20_int * ft_2.float()) + _scatter_bond_add(b2, f_w20_int * ft_2.float())
        b_5_sum = _scatter_bond_add(b1, f_w5_int) + _scatter_bond_add(b2, f_w5_int)
        b_10_sum = _scatter_bond_add(b1, f_w10_int) + _scatter_bond_add(b2, f_w10_int)
        b_spec_sum = _scatter_bond_add(b1, f_spec_int) + _scatter_bond_add(b2, f_spec_int)
        b_nl_sum = _scatter_bond_add(b1, f_nl_int) + _scatter_bond_add(b2, f_nl_int)
        b_max_ppm = torch.maximum(_scatter_bond_max(b1, f_w20), _scatter_bond_max(b2, f_w20))
        b_max_int = torch.maximum(_scatter_bond_max(b1, f_w20_int), _scatter_bond_max(b2, f_w20_int))

        bond_match = torch.stack(
            [
                torch.log1p(b_t0_sum * 10.0),
                b_t0_both,
                torch.log1p(b_t1_sum * 10.0),
                torch.log1p(b_t2_sum * 10.0),
                torch.log1p(b_5_sum * 10.0),
                torch.log1p(b_10_sum * 10.0),
                torch.log1p(b_spec_sum * 10.0),
                torch.log1p(b_nl_sum * 10.0),
                b_max_ppm,
                b_max_int,
            ],
            dim=-1,
        ) * (bond_mask.float() * has_peaks[:, None]).unsqueeze(-1)   # [B, E, 10]

        # ------------------------------------------------------------------ 6. Peak <-> Atom Attribution Bias [B, P, N, 3]
        # Build sparse peak->frag link matrix W_pf [B, P, F] cleanly via scatter_reduce / one-hot
        p_oh = torch.zeros((B, P, F), dtype=torch.float32, device=dev)
        f_idx_arange = torch.arange(F, device=dev)[None, :].expand(B, F)
        b_idx_arange = torch.arange(B, device=dev)[:, None].expand(B, F)
        # Direct ion link (cleavage frags only)
        w_direct = f_w20 * is_cleave
        p_oh[b_idx_arange, f_best_p, f_idx_arange] = w_direct
        pa_direct = torch.bmm(p_oh, M_cl).clamp(0.0, 4.0)            # [B, P, N]
        pa_direct = torch.log1p(pa_direct)

        # Specificity-weighted direct link
        p_oh_spec = torch.zeros((B, P, F), dtype=torch.float32, device=dev)
        p_oh_spec[b_idx_arange, f_best_p, f_idx_arange] = f_spec * is_cleave
        pa_spec = torch.bmm(p_oh_spec, M_cl).clamp(0.0, 2.0)

        # Neutral-loss link
        p_oh_nl = torch.zeros((B, P, F), dtype=torch.float32, device=dev)
        p_oh_nl[b_idx_arange, nl_best_p, f_idx_arange] = nl_w20 * is_cleave
        pa_nl = torch.log1p(torch.bmm(p_oh_nl, M_cl).clamp(0.0, 4.0))

        pa_mask = (q_mask_f[:, :, None] * atom_mask.float()[:, None, :]).unsqueeze(-1)
        pa_bias_feat = torch.stack([pa_direct, pa_spec, pa_nl], dim=-1) * pa_mask  # [B, P, N, 3]

        # ------------------------------------------------------------------ 7. Global Match Summary [B, 28] (exact 0.0 if empty!)
        def _exp_frac(m_bool: torch.Tensor) -> torch.Tensor:
            return (q_int_frac * m_bool.float()).sum(dim=1)

        exp_5 = _exp_frac(pk_m5)
        exp_10 = _exp_frac(pk_m10)
        exp_20 = _exp_frac(pk_m20)
        exp_t0 = _exp_frac((pk_ppm_t0 <= 20.0) & q_mask)
        exp_t0_10 = _exp_frac((pk_ppm_t0 <= 10.0) & q_mask)
        exp_t1 = _exp_frac((pk_ppm_t1 <= 20.0) & q_mask)
        exp_t2 = _exp_frac((pk_ppm_t2 <= 20.0) & q_mask)
        exp_t3 = _exp_frac((pk_ppm_t3 <= 20.0) & q_mask)
        exp_nl = _exp_frac((pk_ppm_nl <= 20.0) & q_mask)
        exp_prec = _exp_frac(pk_is_prec)
        exp_prim = _exp_frac(pk_prim_c)
        exp_zh = _exp_frac(pk_zero_h)

        # Specificity-weighted explained intensity
        exp_spec = (q_int_frac * pk_spec * pk_m20.float()).sum(dim=1)
        # Count fraction of matched peaks
        n_pk_f = q_mask_f.sum(dim=1).clamp(min=1.0)
        cnt_5 = pk_m5.float().sum(dim=1) / n_pk_f
        cnt_10 = pk_m10.float().sum(dim=1) / n_pk_f
        cnt_20 = pk_m20.float().sum(dim=1) / n_pk_f

        # Unexplained major peak penalties (top-5 & max unexplained peak intensity)
        unexp_int = q_int_safe * pk_unexp.float()
        max_unexp = unexp_int.amax(dim=1)
        unexp_frac = (q_int_frac * pk_unexp.float()).sum(dim=1)
        # Top-5 peak explained rate
        top5_k = min(5, P)
        top5_idx = torch.topk(q_int_safe, k=top5_k, dim=1).indices
        top5_m = torch.gather(pk_m20.float(), 1, top5_idx)
        top5_v = torch.gather(q_mask_f, 1, top5_idx)
        top5_exp = (top5_m * top5_v).sum(dim=1) / top5_v.sum(dim=1).clamp(min=1.0)
        top5_t0 = (torch.gather(((pk_ppm_t0 <= 20.0) & q_mask).float(), 1, top5_idx) * top5_v).sum(dim=1) / top5_v.sum(dim=1).clamp(min=1.0)

        # Intensity-weighted ppm accuracy among matched peaks
        w_ppm = (q_int_frac * (1.0 - pk_ppm_norm) * pk_m20.float()).sum(dim=1) / exp_20.clamp(min=1e-4)
        w_ppm = torch.where(exp_20 > 1e-4, w_ppm, torch.zeros_like(w_ppm))

        # Complementary-pair cleavage support & atom/bond coverage
        n_a_f = atom_mask.float().sum(dim=1).clamp(min=1.0)
        n_e_f = bond_mask.float().sum(dim=1).clamp(min=1.0)
        atom_cov = ((a_sum_all > 0.0) & atom_mask).float().sum(dim=1) / n_a_f
        atom_t0_cov = ((a_sum_t0 > 0.0) & atom_mask).float().sum(dim=1) / n_a_f
        bond_cov = (((b_t0_sum + b_t1_sum + b_t2_sum) > 0.0) & bond_mask).float().sum(dim=1) / n_e_f
        both_halves_cov = (b_t0_both * bond_mask.float()).sum(dim=1) / n_e_f

        # Matched fragment precision (fraction of candidate cleavage frags that matched a peak)
        n_cl_f = (frag_valid & (frag_type != 3)).float().sum(dim=1).clamp(min=1.0)
        frag_prec = (f_m20 & (frag_type != 3)).float().sum(dim=1) / n_cl_f

        # Precursor consistency (clamped smooth match in [0, 1], gated by has_peaks)
        prec_err_ppm = torch.abs(prec_mz - exp_prec_mz) / exp_prec_mz.clamp(min=200.0) * 1e6
        prec_match_s = torch.exp(-0.5 * (prec_err_ppm / 15.0).clamp(0.0, 10.0) ** 2)

        # Intensity-weighted cosine-like sqrt explained fraction (mirrors entropy/hybrid sensitivity!)
        q_sqrt = torch.sqrt(q_int_safe.clamp(min=0.0))
        q_sqrt_sum = q_sqrt.sum(dim=1).clamp(min=1e-9)
        exp_sqrt_10 = (q_sqrt * pk_m10.float()).sum(dim=1) / q_sqrt_sum

        glob_match = torch.stack(
            [
                exp_5,
                exp_10,
                exp_20,
                exp_t0,
                exp_t0_10,
                exp_t1,
                exp_t2,
                exp_t3,
                exp_nl,
                exp_prec,
                exp_prim,
                exp_zh,
                exp_spec,
                cnt_5,
                cnt_10,
                cnt_20,
                max_unexp,
                unexp_frac,
                top5_exp,
                top5_t0,
                w_ppm,
                atom_cov,
                atom_t0_cov,
                bond_cov,
                both_halves_cov,
                frag_prec,
                prec_match_s,
                exp_sqrt_10,
            ],
            dim=-1,
        ) * has_peaks[:, None]  # [B, 28], IDENTICALLY 0.0 when q_mask is empty!

        return {
            "atom_match": atom_match,
            "bond_match": bond_match,
            "peak_match": peak_match,
            "pa_bias_feat": pa_bias_feat,
            "glob_match": glob_match,
            "has_peaks": has_peaks,
        }
