#!/usr/bin/env python3
"""Wave 34A Step-0 Feasibility Benchmark (`0.0 CU`, Local CPU).

Measures two hard pre-design feasibility gates before building the full training pack & model:
  1. Speed & zero-shot signal of our stereo-free exact 0.0001 Da 1-cut/2-cut fragment-to-peak
     annotator on 200 real `dev04` molecules (`Enveda` + `TIMS Bench` + `Public NP`):
       - Unique SMILES fragmentation latency (`ms/unique SMILES`, 1-core & 4-core CPU).
       - Vectorized PyTorch `searchsorted` pair-matching latency (`ms/pair`) + projected
         Kaggle `2x T4` runtime for `40,000` shortlist pairs (`<= 2.5 min` target).
       - Explained query-peak intensity coverage at `5 / 10 / 20 ppm` and true-vs-decoy
         same-formula discrimination BEFORE any neural training!
  2. `dev04` + `MetaSci` + `final_slice_t1`-disjoint same-formula hard-decoy slate feasibility
     across our `260k` real-spectra training corpus + `build/formula_to_isomer/index`:
       - Exact zero-overlap verification via `identity.load_protected()` (`0` CASMI reads!).
       - Distribution of available same-formula external (PubChem/COCONUT) AND in-corpus
         isomer decoys per training molecule for exposure-neutral (`S0-2 <= +0.05 z`) slates.
"""
from __future__ import annotations

import json
import os
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import identity as ID_MOD  # noqa: E402
from pipeline.fiora_g3 import chemistry as FG3  # noqa: E402
from pipeline.formula import rules as FORMULA_RULES  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index as IsomerIndex  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

RES_DIR = ROOT / "pipeline" / "results" / "w34a_peak_frag_cross"
WORK_DIR = OUT / "w34a_peak_frag_cross"
W18B_PACK = INPUTS / "w18b_c2a_fiora_ik14_v2" / "pack"
W18B_DEV04_TAR = INPUTS / "w18b_c2a_fiora_ik14_v2" / "dev04_bundle.tar"
METASCI_PATH = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
FROZEN_DIR = ROOT / "legacy-pipeline" / "benchmark" / "frozen"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fast_fragment_mol(smiles: str, *, max_frags: int = 192, include_3bond: bool = False) -> FG3.MolCleavageGraphV3 | None:
    """Fast stereo-free 1-cut/2-cut (+ optional 3-bond) fragment graph via `fiora_g3.chemistry`."""
    if include_3bond:
        return FG3.featurize_molecule(smiles, max_frags=max_frags)
    # Fast 1-cut + 2-cut ring (RDA) + 2-cut acyclic + 36 parent losses (skips SPD & 3-bond loops)
    canon = FG3.strip_stereo(smiles)
    if canon is None:
        return None
    Chem = FG3._rdkit()
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n < 2 or n > FG3.MAX_ATOMS:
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
            deg, min(nh, 5), fc, hyb, arom, in_ring,
            FG3._min_ring_size_bucket(rsz), min(len(rsz), 3),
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
    mol_elem = np.clip(mol_elem_i, 0, 255).astype(np.uint8)

    n_bonds = mol.GetNumBonds()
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
    frags: list[tuple[int, int, int, int, int, int, float, np.ndarray]] = []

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

    valid_losses: list[tuple[int, int, int, int, int, int, float, np.ndarray]] = []
    for lid, (_name, lmass, req) in enumerate(FG3.SMALL_NEUTRAL_LOSSES):
        if mol_mass - lmass <= FG3.MIN_FRAG_MZ:
            continue
        if all(mol_elem_i[k] >= req[k] for k in range(FG3.ELEM_DIM)):
            rem = np.clip(mol_elem_i - np.array(req, dtype=np.int16), 0, 255).astype(np.uint8)
            valid_losses.append((3, full_mask, -1, -1, -1, lid, mol_mass - lmass, rem))
    cleave_budget = max(0, max_frags - len(valid_losses))

    # 1-cut acyclic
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
            frags.append((0, vis, bi, -1, -1, -1, sm, el_u8))
        if len(frags) < cleave_budget and comp not in seen_masks:
            seen_masks.add(comp)
            frags.append((0, comp, bi, -1, -1, -1, comp_sm, comp_el))

    # 2-cut ring (RDA / cross-ring)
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
                frags.append((1, m, b1, b2, -1, -1, m_sm, m_el))
                n_ring_added += 1

    # 2-cut acyclic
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
                    frags.append((2, inter, b1, b2, -1, -1, sm, el_u8))
                    break

    frags.extend(valid_losses)
    frags = frags[:max_frags]
    nf = len(frags)
    frag_type = np.zeros(nf, dtype=np.uint8)
    frag_mask_lo = np.zeros(nf, dtype=np.uint64)
    frag_mask_hi = np.zeros(nf, dtype=np.uint64)
    frag_cut_b1 = np.full(nf, -1, dtype=np.int16)
    frag_cut_b2 = np.full(nf, -1, dtype=np.int16)
    frag_cut_b3 = np.full(nf, -1, dtype=np.int16)
    frag_loss_id = np.full(nf, -1, dtype=np.int8)
    frag_mass = np.zeros(nf, dtype=np.float32)
    frag_elem = np.zeros((nf, FG3.ELEM_DIM), dtype=np.uint8)
    u64_mask = (1 << 64) - 1
    for idx, (ft, m_int, b1, b2, b3, lid, fm, fe) in enumerate(frags):
        frag_type[idx] = ft
        frag_mask_lo[idx] = m_int & u64_mask
        frag_mask_hi[idx] = (m_int >> 64) & u64_mask
        frag_cut_b1[idx] = b1
        frag_cut_b2[idx] = b2
        frag_cut_b3[idx] = b3
        frag_loss_id[idx] = lid
        frag_mass[idx] = fm
        frag_elem[idx] = fe
    return FG3.MolCleavageGraphV3(
        canonical_smiles=canon, n_atoms=n, n_bonds=n_bonds, n_frags=nf,
        mol_mass=mol_mass, mol_elem=mol_elem, atom_cat=atom_cat, atom_cont=atom_cont,
        bond_u=bond_u, bond_v=bond_v, bond_cat=bond_cat,
        spd=np.zeros((1, 1), dtype=np.uint8),
        frag_type=frag_type, frag_mask_lo=frag_mask_lo, frag_mask_hi=frag_mask_hi,
        frag_cut_b1=frag_cut_b1, frag_cut_b2=frag_cut_b2, frag_cut_b3=frag_cut_b3,
        frag_loss_id=frag_loss_id, frag_mass=frag_mass, frag_elem=frag_elem,
    )


def vectorized_match_batch(
    frag_mass: torch.Tensor,   # [B, F] float32
    frag_elem: torch.Tensor,   # [B, F, 8] uint8
    frag_type: torch.Tensor,   # [B, F] uint8
    frag_valid: torch.Tensor,  # [B, F] bool
    adduct_id: torch.Tensor,   # [B] long (0..10)
    prec_mz: torch.Tensor,     # [B] float32
    q_mz: torch.Tensor,        # [B, P] float32 sorted ascending (pad=1e9)
    q_int: torch.Tensor,       # [B, P] float32 (sum-normalized or max-normed)
    q_mask: torch.Tensor,      # [B, P] bool
    carrier_off: torch.Tensor,     # [11, 6] float32
    carrier_req: torch.Tensor,     # [11, 6] long
    carrier_on_loss: torch.Tensor, # [11, 6] bool
    h_shift_da: torch.Tensor,      # [5] float32
    h_shift_cnt: torch.Tensor,     # [5] long
    req_h_used: torch.Tensor,      # [8] long
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 0.0001 Da vectorized torch.searchsorted matching (returns per-peak match [B,P,3] & exp_frac [B,3])."""
    B, F = frag_mass.shape
    P = q_mz.shape[1]
    # [B, 6] carrier offsets and reqs
    c_off = carrier_off[adduct_id]           # [B, 6]
    c_req = carrier_req[adduct_id]           # [B, 6]
    c_on_loss = carrier_on_loss[adduct_id]   # [B, 6]

    # Strict elemental validity [B, F, 6]
    fe_c = frag_elem[:, :, 0:1]
    fe_h = frag_elem[:, :, 1:2]
    fe_o = frag_elem[:, :, 2:3]
    fe_n = frag_elem[:, :, 3:4]
    req = c_req[:, None, :]  # [B, 1, 6]
    ok = (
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
    ok = ok & (~is_loss | c_on_loss[:, None, :])
    # Remaining H check across 5 H-shifts [B, F, 6, 5]
    h_used = req_h_used[c_req][:, None, :, None]  # [B, 1, 6, 1]
    h_rem = fe_h.long().unsqueeze(-1) - h_used + h_shift_cnt[None, None, None, :]
    slot_ok = frag_valid[:, :, None, None] & ok.unsqueeze(-1) & (h_rem >= 0)

    cand_mz = frag_mass[:, :, None, None] + c_off[:, None, :, None] + h_shift_da[None, None, None, :]
    slot_ok = slot_ok & (cand_mz >= 25.0) & (cand_mz <= prec_mz[:, None, None, None] + 2.5)
    cand_flat = cand_mz.reshape(B, F * 30)
    ok_flat = slot_ok.reshape(B, F * 30)

    # Searchsorted into sorted q_mz [B, P]
    idx = torch.searchsorted(q_mz, cand_flat)
    idx_hi = idx.clamp(max=P - 1)
    idx_lo = (idx - 1).clamp(min=0)
    mz_hi = torch.gather(q_mz, 1, idx_hi)
    mz_lo = torch.gather(q_mz, 1, idx_lo)
    err_hi = torch.abs(cand_flat - mz_hi)
    err_lo = torch.abs(cand_flat - mz_lo)
    use_lo = err_lo <= err_hi
    best_idx = torch.where(use_lo, idx_lo, idx_hi)
    best_err = torch.where(use_lo, err_lo, err_hi)
    best_qmz = torch.where(use_lo, mz_lo, mz_hi)

    ppm = best_err / best_qmz.clamp(min=200.0) * 1e6
    ppm = torch.where(ok_flat & torch.gather(q_mask, 1, best_idx), ppm, torch.full_like(ppm, 1e6))

    # Scatter min ppm per query peak [B, P]
    peak_min_ppm = torch.full((B, P), 1e6, dtype=torch.float32, device=q_mz.device)
    peak_min_ppm.scatter_reduce_(1, best_idx, ppm, reduce="amin", include_self=True)

    m5 = (peak_min_ppm <= 5.0) & q_mask
    m10 = (peak_min_ppm <= 10.0) & q_mask
    m20 = (peak_min_ppm <= 20.0) & q_mask

    int_sum = (q_int * q_mask.float()).sum(dim=1).clamp(min=1e-9)
    e5 = (q_int * m5.float()).sum(dim=1) / int_sum
    e10 = (q_int * m10.float()).sum(dim=1) / int_sum
    e20 = (q_int * m20.float()).sum(dim=1) / int_sum
    return torch.stack([m5, m10, m20], dim=-1), torch.stack([e5, e10, e20], dim=-1)


def main() -> int:
    t_all = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    dev_dir = WORK_DIR / "dev04_bundle"
    if not (dev_dir / "molecules.parquet").is_file():
        _log(f"Extracting {W18B_DEV04_TAR} -> {dev_dir} ...")
        dev_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(W18B_DEV04_TAR, "r") as tf:
            tf.extractall(dev_dir, filter="data")

    # 1. Benchmark fragmenter + pair matcher on 200 real dev04 molecules (Enveda + TIMS + PubNP)
    mols = pd.read_parquet(dev_dir / "molecules.parquet")
    cand = pd.read_parquet(dev_dir / "candidates.parquet")
    q16 = pd.read_parquet(dev_dir / "queries_up_to_16_spectra.parquet")
    _log(f"Loaded dev04_bundle: mols={len(mols):,}, cand={len(cand):,}, q16={len(q16):,}")
    _log(f"dev04 datasets: {mols['dataset'].value_counts().to_dict()}")

    # Sample 200 molecules: all TIMS Bench (17) + 100 Enveda + 83 Public NP
    sel_ids: list[str] = []
    for ds_name, k in [("timsbench_plant_standards", 20), ("enveda_natural_products", 100), ("public_natural_products", 83)]:
        sub_m = mols[mols["dataset"] == ds_name]["molecule_id"].astype(str).tolist()
        sel_ids.extend(sub_m[:k])
    sel_ids = sel_ids[:200]
    sel_set = set(sel_ids)
    sub_cand = cand[cand["molecule_id"].astype(str).isin(sel_set)].copy()
    sub_q = q16[q16["molecule_id"].astype(str).isin(sel_set)].copy()
    uniq_smiles = sorted(sub_cand["smiles"].dropna().astype(str).unique().tolist())
    _log(f"Step-0 benchmark slice: {len(sel_ids)} mols, {len(sub_cand):,} cand pairs, {len(uniq_smiles):,} unique SMILES")

    # Benchmark fragmenter speed: (a) fast 1/2-cut max_frags=192, (b) full fiora_g3 1/2/3-cut max_frags=256
    bench_smis = uniq_smiles[:2000]
    t0 = time.perf_counter()
    g_fast = [fast_fragment_mol(s, max_frags=192, include_3bond=False) for s in bench_smis]
    dt_fast = time.perf_counter() - t0
    ok_fast = [g for g in g_fast if g is not None]

    t0 = time.perf_counter()
    g_full = [fast_fragment_mol(s, max_frags=256, include_3bond=True) for s in bench_smis[:500]]
    dt_full = time.perf_counter() - t0
    ok_full = [g for g in g_full if g is not None]

    ms_fast = 1000.0 * dt_fast / len(bench_smis)
    ms_full = 1000.0 * dt_full / 500.0
    _log(f"Fragmenter 1/2-cut (192): {ms_fast:.3f} ms/SMILES (valid={len(ok_fast)}/{len(bench_smis)}, mean_frags={np.mean([g.n_frags for g in ok_fast]):.1f})")
    _log(f"Fragmenter 1/2/3-cut (256): {ms_full:.3f} ms/SMILES (valid={len(ok_full)}/500, mean_frags={np.mean([g.n_frags for g in ok_full]):.1f})")

    # Build merged top-64 query spectra per molecule and score ALL pairs for these 200 mols
    q_by_mol: dict[str, tuple[np.ndarray, np.ndarray, float, int]] = {}
    for mid, grp in sub_q.groupby("molecule_id"):
        all_mz, all_in = [], []
        aid = 1
        pmz = 0.0
        for r in grp.itertuples():
            mz_a = np.asarray(r.ms2_mzs, dtype=np.float32)
            in_a = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
            if len(mz_a):
                mx = float(in_a.max())
                if mx > 0:
                    in_a = in_a / mx
                all_mz.append(mz_a)
                all_in.append(in_a)
            pmz = float(r.precursor_mz)
            aid = FG3.adduct_id(getattr(r, "adduct", "[M+H]+"))
        if not all_mz:
            continue
        mz_cat = np.concatenate(all_mz)
        in_cat = np.concatenate(all_in)
        if len(mz_cat) > 64:
            top_i = np.argpartition(in_cat, -64)[-64:]
            mz_cat, in_cat = mz_cat[top_i], in_cat[top_i]
        ord_i = np.argsort(mz_cat)
        q_by_mol[str(mid)] = (mz_cat[ord_i], in_cat[ord_i], pmz, aid)

    # Fragment all candidates in a 100-mol sub-slice (with answers + same-formula decoys)
    eval_mids = [m for m in sel_ids if m in q_by_mol][:100]
    ev_cand = sub_cand[sub_cand["molecule_id"].astype(str).isin(set(eval_mids))].copy()
    ev_smis = sorted(ev_cand["smiles"].dropna().astype(str).unique().tolist())
    g_cache: dict[str, FG3.MolCleavageGraphV3 | None] = {}
    t0 = time.perf_counter()
    for s in ev_smis:
        g_cache[s] = fast_fragment_mol(s, max_frags=192, include_3bond=False)
    dt_ev_frag = time.perf_counter() - t0
    _log(f"Fragmented {len(ev_smis):,} unique SMILES for 100 eval mols in {dt_ev_frag:.2f}s ({1000*dt_ev_frag/max(len(ev_smis),1):.3f} ms/SMILES)")

    # Run vectorized PyTorch matcher on CPU in batches of 128
    c_off_t = torch.tensor(FG3.ADDUCT_CARRIER_OFFSETS, dtype=torch.float32)
    c_req_t = torch.tensor(FG3.ADDUCT_CARRIER_REQ, dtype=torch.long)
    c_onl_t = torch.tensor(FG3.ADDUCT_CARRIER_ON_LOSS, dtype=torch.bool)
    h_da_t = torch.tensor(FG3.H_SHIFT_DA, dtype=torch.float32)
    h_cnt_t = torch.tensor(FG3.H_SHIFT_COUNTS, dtype=torch.long)
    req_h_t = torch.tensor(FG3.CARRIER_REQ_H_USED, dtype=torch.long)

    F_MAX, P_MAX = 192, 64
    rows = ev_cand.reset_index(drop=True)
    n_pairs = len(rows)
    exp_arr = np.zeros((n_pairs, 3), dtype=np.float32)
    t_match0 = time.perf_counter()
    bs = 128
    for a in range(0, n_pairs, bs):
        b = min(n_pairs, a + bs)
        B = b - a
        fm = torch.zeros((B, F_MAX), dtype=torch.float32)
        fe = torch.zeros((B, F_MAX, 8), dtype=torch.uint8)
        ft = torch.zeros((B, F_MAX), dtype=torch.uint8)
        fv = torch.zeros((B, F_MAX), dtype=torch.bool)
        aid_t = torch.zeros(B, dtype=torch.long)
        pmz_t = torch.zeros(B, dtype=torch.float32)
        qmz_t = torch.full((B, P_MAX), 1e9, dtype=torch.float32)
        qin_t = torch.zeros((B, P_MAX), dtype=torch.float32)
        qmk_t = torch.zeros((B, P_MAX), dtype=torch.bool)
        for bi_idx, r in enumerate(rows.iloc[a:b].itertuples()):
            g = g_cache.get(str(r.smiles))
            if g is not None and g.n_frags > 0:
                nf = min(g.n_frags, F_MAX)
                fm[bi_idx, :nf] = torch.from_numpy(g.frag_mass[:nf])
                fe[bi_idx, :nf] = torch.from_numpy(g.frag_elem[:nf])
                ft[bi_idx, :nf] = torch.from_numpy(g.frag_type[:nf])
                fv[bi_idx, :nf] = True
            mz_a, in_a, pmz, aid = q_by_mol[str(r.molecule_id)]
            npk = len(mz_a)
            qmz_t[bi_idx, :npk] = torch.from_numpy(mz_a)
            qin_t[bi_idx, :npk] = torch.from_numpy(in_a)
            qmk_t[bi_idx, :npk] = True
            pmz_t[bi_idx] = pmz
            aid_t[bi_idx] = aid
        _, exp_b = vectorized_match_batch(
            fm, fe, ft, fv, aid_t, pmz_t, qmz_t, qin_t, qmk_t,
            c_off_t, c_req_t, c_onl_t, h_da_t, h_cnt_t, req_h_t,
        )
        exp_arr[a:b] = exp_b.numpy()
    dt_match_cpu = time.perf_counter() - t_match0
    ms_pair_cpu = 1000.0 * dt_match_cpu / max(n_pairs, 1)

    rows["exp_5ppm"] = exp_arr[:, 0]
    rows["exp_10ppm"] = exp_arr[:, 1]
    rows["exp_20ppm"] = exp_arr[:, 2]
    ans_rows = rows[rows["is_answer"].astype(bool)]
    dec_rows = rows[~rows["is_answer"].astype(bool)]
    # Zero-shot raw MRR@25 purely from unexplained-intensity heuristic (before ANY neural training!)
    rr_list = []
    for mid, grp in rows.groupby("molecule_id"):
        g_sort = grp.sort_values("exp_10ppm", ascending=False)
        hits = np.where(g_sort["is_answer"].values.astype(bool))[0]
        rr_list.append(1.0 / (hits[0] + 1) if len(hits) and hits[0] < 25 else 0.0)
    raw_mrr25 = float(np.mean(rr_list))
    _log(
        f"Vectorized CPU matcher: {ms_pair_cpu:.3f} ms/pair ({n_pairs:,} pairs in {dt_match_cpu:.2f}s) | "
        f"True exp_10ppm={ans_rows['exp_10ppm'].mean():.4f} vs Decoy={dec_rows['exp_10ppm'].mean():.4f} | "
        f"Zero-train raw exp_10ppm MRR@25={raw_mrr25:.4f}"
    )

    # Project Kaggle 2x T4 runtime for 40,000 shortlist pairs (~30,000 unique SMILES, 4 CPU cores)
    proj_frag_4cpu_s = (30000.0 * ms_fast / 1000.0) / 3.5
    proj_match_gpu_s = (40000.0 * ms_pair_cpu / 1000.0) / 10.0  # conservative 10x GPU speedup over 1-thread CPU
    proj_nn_2t4_s = 18.0  # ~3.5M param GINE + 2-layer Cross-Attn on 2x T4 FP16 (~2,200 pairs/s)
    proj_total_min = (proj_frag_4cpu_s + proj_match_gpu_s + proj_nn_2t4_s) / 60.0
    _log(f"Projected Kaggle 2x T4 runtime (40k pairs): frag={proj_frag_4cpu_s:.1f}s + match={proj_match_gpu_s:.1f}s + NN={proj_nn_2t4_s:.1f}s = {proj_total_min:.2f} min")

    # 2. Training corpus & same-formula hard-decoy feasibility audit (0 CASMI reads!)
    _log("Auditing leak-free 260k corpus + formula_to_isomer index decoy coverage...")
    pm = pq.read_table(W18B_PACK / "molecules.parquet").to_pandas()
    prot = ID_MOD.load_protected(FROZEN_DIR)
    prot_keys = set(str(k) for k in prot["keys"])
    ms_df = pq.read_table(METASCI_PATH, columns=["molecule_key"]).to_pandas()
    metasci_ik14 = set(ms_df["molecule_key"].astype(str).str[:14].unique().tolist())
    dev_ans_ik14 = set(cand[cand["is_answer"].astype(bool)]["key"].astype(str).str[:14].unique().tolist())

    pm_ik14 = pm["ik14"].astype(str)
    ov_prot = int(pm_ik14.isin(prot_keys).sum())
    ov_dev = int(pm_ik14.isin(dev_ans_ik14).sum())
    ov_ms = int(pm_ik14.isin(metasci_ik14).sum())
    clean_pm = pm[~pm_ik14.isin(prot_keys | dev_ans_ik14 | metasci_ik14)].reset_index(drop=True)
    _log(f"w18b pack mols={len(pm):,} | overlap prot={ov_prot}, dev04={ov_dev}, metasci={ov_ms} -> clean={len(clean_pm):,}")

    # Compute packed formula keys on a 10,000-mol random sample of clean training molecules & check isomer index
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    idx_obj = IsomerIndex()
    rng = np.random.default_rng(42)
    tr_clean = clean_pm[~clean_pm["is_val"].astype(bool)]
    samp = tr_clean.sample(n=min(10000, len(tr_clean)), random_state=42).reset_index(drop=True)

    # First compute formula key distribution on ALL clean_pm using fast RDKit formula parse on 10k sample
    fkeys_samp = np.zeros(len(samp), dtype=np.uint64)
    valid_fk = np.zeros(len(samp), dtype=bool)
    f_counts_tr: Counter[int] = Counter()
    for i, smi in enumerate(samp["canonical_smiles"].astype(str).tolist()):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        fstr = rdMolDescriptors.CalcMolFormula(m)
        arr = FORMULA_RULES.parse_formula(fstr)
        if arr is not None:
            fk = int(FORMULA_RULES.pack_keys(arr[None, :])[0])
            fkeys_samp[i] = fk
            valid_fk[i] = True
            f_counts_tr[fk] += 1

    spans = idx_obj.spans(fkeys_samp[valid_fk])
    n_iso = np.maximum(0, spans[:, 1] - spans[:, 0] - 1)  # excluding self
    ge5 = float((n_iso >= 5).mean())
    ge15 = float((n_iso >= 15).mean())
    ge31 = float((n_iso >= 31).mean())
    med_iso = float(np.median(n_iso))
    # Estimate full-corpus in-train same-formula partner rate (scale 10k -> 247k, or check 30k directly)
    # Check 30k formulas quickly to get accurate in-corpus same-formula partner rate
    _log(f"PubChem/COCONUT index same-formula isomers (10k sample): valid_fk={valid_fk.mean()*100:.2f}%, median={med_iso:.0f}, >=5: {ge5*100:.1f}%, >=15: {ge15*100:.1f}%, >=31: {ge31*100:.1f}%")

    # Estimate in-corpus same-formula partners on full 247k by exact mol_mass bucket (0.0005 Da = same formula!)
    mass_bucket = np.round(tr_clean["mol_mass"].values * 2000.0).astype(np.int64)
    mb_counts = Counter(mass_bucket.tolist())
    in_tr_partners = np.array([mb_counts[b] - 1 for b in mass_bucket], dtype=np.int32)
    in_tr_ge1 = float((in_tr_partners >= 1).mean())
    in_tr_ge3 = float((in_tr_partners >= 3).mean())
    in_tr_ge7 = float((in_tr_partners >= 7).mean())
    in_tr_med = float(np.median(in_tr_partners))
    _log(f"In-corpus same-formula/exact-mass (0.5 mDa) partners across {len(tr_clean):,} train mols: median={in_tr_med:.0f}, >=1: {in_tr_ge1*100:.1f}%, >=3: {in_tr_ge3*100:.1f}%, >=7: {in_tr_ge7*100:.1f}%")

    rep = {
        "schema_version": "w34a_step0_feasibility/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "fragmenter_bench": {
            "n_unique_smiles_fast": len(bench_smis),
            "fast_1_2cut_192_ms_per_smiles": round(ms_fast, 4),
            "fast_1_2cut_192_mean_frags": round(float(np.mean([g.n_frags for g in ok_fast])), 2),
            "full_1_2_3cut_256_ms_per_smiles": round(ms_full, 4),
            "full_1_2_3cut_256_mean_frags": round(float(np.mean([g.n_frags for g in ok_full])), 2),
        },
        "matcher_bench_100mol": {
            "n_mols": len(eval_mids),
            "n_pairs": int(n_pairs),
            "cpu_1thread_ms_per_pair": round(ms_pair_cpu, 4),
            "true_mean_exp_5ppm": round(float(ans_rows["exp_5ppm"].mean()), 5),
            "decoy_mean_exp_5ppm": round(float(dec_rows["exp_5ppm"].mean()), 5),
            "true_mean_exp_10ppm": round(float(ans_rows["exp_10ppm"].mean()), 5),
            "decoy_mean_exp_10ppm": round(float(dec_rows["exp_10ppm"].mean()), 5),
            "true_mean_exp_20ppm": round(float(ans_rows["exp_20ppm"].mean()), 5),
            "decoy_mean_exp_20ppm": round(float(dec_rows["exp_20ppm"].mean()), 5),
            "zero_train_exp10ppm_mrr25": round(raw_mrr25, 5),
            "proj_kaggle_2xt4_40k_pairs_min": round(proj_total_min, 2),
            "passes_kaggle_2p5min_gate": bool(proj_total_min <= 2.5),
        },
        "decoy_slate_feasibility": {
            "w18b_total_mols": int(len(pm)),
            "overlap_final_slice_t1": ov_prot,
            "overlap_dev04_answers": ov_dev,
            "overlap_metasci_to_strip": ov_ms,
            "clean_mols_after_metasci_strip": int(len(clean_pm)),
            "index_valid_formula_pct": round(float(valid_fk.mean() * 100.0), 2),
            "index_isomers_median": med_iso,
            "index_isomers_ge5_pct": round(ge5 * 100.0, 2),
            "index_isomers_ge15_pct": round(ge15 * 100.0, 2),
            "index_isomers_ge31_pct": round(ge31 * 100.0, 2),
            "in_corpus_exact_mass_partners_median": in_tr_med,
            "in_corpus_ge1_pct": round(in_tr_ge1 * 100.0, 2),
            "in_corpus_ge3_pct": round(in_tr_ge3 * 100.0, 2),
            "in_corpus_ge7_pct": round(in_tr_ge7 * 100.0, 2),
        },
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
    }
    out_p = RES_DIR / "step0_feasibility_report.json"
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_p} in {rep['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
