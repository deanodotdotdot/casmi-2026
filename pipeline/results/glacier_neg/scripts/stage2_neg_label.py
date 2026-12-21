"""Negative-mode exact depth-<=3 MAGMa breakpoint enumerator & Stage 2 label builder.

Adapts `simulator_timstof/scripts/stage2_label.py` to negative-mode ion physics matching
`TrainableGLACIER._compute_masses_and_valid` exactly:
  - shift 0: [F - H]-            (DEPROT_SHIFT = -H + e, dh in [-min(fh, 6), +min(total_h - fh, 6)])
  - shift 1: [F]-.               (RADICAL_NEG_SHIFT = +e)
  - shift 2: [F - H - H2O]-      (requires O >= 1, fh + dh >= 3)
  - shift 3: [F - H - 2H2O]-     (requires O >= 2, fh + dh >= 5)
  - shift 4: [F - H - CO2]-      (requires C >= 1, O >= 2, fh + dh >= 1)
  - shift 5: [F - H - CO]-       (requires C >= 1, O >= 1, fh + dh >= 1)

Labels all `split in {"train", "val"}` negative spectra locally on CPU and reports the exact
explained-intensity ceiling (base vs +H2O/2H2O/CO2/CO, overall, per adduct, C,H,O, glycosides).

Usage:
  .venv/bin/python -I pipeline/results/glacier_neg/scripts/stage2_neg_label.py [--processes 24]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import neg_common as C  # noqa: E402
from pipeline.glacier import _chem as gchem  # noqa: E402
from pipeline.glacier.timstof import LOSSES  # noqa: E402
from pipeline.paths import lock  # noqa: E402

RDLogger.DisableLog("rdApp.*")

H_MASS = float(gchem.ELEMENT_TO_MASS["H"])
DEPROT_SHIFT = float(gchem.ion2mass["[M-H]-"])
RADICAL_NEG_SHIFT = float(gchem.ELECTRON_MASS)
H2O_MASS = float(LOSSES["H2O"][0])
H2O2_MASS = float(LOSSES["2H2O"][0])
CO2_MASS = float(LOSSES["CO2"][0])
CO_MASS = float(LOSSES["CO"][0])
MAX_BROKEN_BONDS = 6


@njit(cache=True)
def _popcount64(x: np.uint64) -> int:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def _ctz64(x: np.uint64) -> int:
    n = 0
    if (x & np.uint64(0x00000000FFFFFFFF)) == np.uint64(0):
        n += 32
        x >>= np.uint64(32)
    if (x & np.uint64(0x000000000000FFFF)) == np.uint64(0):
        n += 16
        x >>= np.uint64(16)
    if (x & np.uint64(0x00000000000000FF)) == np.uint64(0):
        n += 8
        x >>= np.uint64(8)
    if (x & np.uint64(0x000000000000000F)) == np.uint64(0):
        n += 4
        x >>= np.uint64(4)
    if (x & np.uint64(0x0000000000000003)) == np.uint64(0):
        n += 2
        x >>= np.uint64(2)
    if (x & np.uint64(0x0000000000000001)) == np.uint64(0):
        n += 1
    return n


@njit(cache=True)
def _bfs_component(seed: int, rem_lo: np.uint64, rem_hi: np.uint64, adj_lo: np.ndarray, adj_hi: np.ndarray):
    if seed < 64:
        b_lo = np.uint64(1) << np.uint64(seed)
        b_hi = np.uint64(0)
    else:
        b_lo = np.uint64(0)
        b_hi = np.uint64(1) << np.uint64(seed - 64)
    comp_lo, comp_hi = b_lo, b_hi
    front_lo, front_hi = b_lo, b_hi
    rem_lo &= ~b_lo
    rem_hi &= ~b_hi
    nbr_lo = np.uint64(0)
    nbr_hi = np.uint64(0)

    while front_lo != np.uint64(0) or front_hi != np.uint64(0):
        nxt_lo = np.uint64(0)
        nxt_hi = np.uint64(0)
        f = front_lo
        while f != np.uint64(0):
            u = _ctz64(f)
            f &= f - np.uint64(1)
            al, ah = adj_lo[u], adj_hi[u]
            nbr_lo |= al
            nbr_hi |= ah
            nxt_lo |= al & rem_lo
            nxt_hi |= ah & rem_hi
        f = front_hi
        while f != np.uint64(0):
            u = 64 + _ctz64(f)
            f &= f - np.uint64(1)
            al, ah = adj_lo[u], adj_hi[u]
            nbr_lo |= al
            nbr_hi |= ah
            nxt_lo |= al & rem_lo
            nxt_hi |= ah & rem_hi
        rem_lo &= ~nxt_lo
        rem_hi &= ~nxt_hi
        comp_lo |= nxt_lo
        comp_hi |= nxt_hi
        front_lo, front_hi = nxt_lo, nxt_hi

    return comp_lo, comp_hi, nbr_lo & ~comp_lo, nbr_hi & ~comp_hi, rem_lo, rem_hi


@njit(cache=True)
def _comp_props_neg(
    comp_lo: np.uint64,
    comp_hi: np.uint64,
    atom_mass: np.ndarray,
    atom_c: np.ndarray,
    atom_h: np.ndarray,
    atom_o: np.ndarray,
    bp0: int,
    bp1: int,
    bp2: int,
    k: int,
    bond_cost: np.ndarray,
) -> tuple[float, int, int, int, int, int]:
    m = 0.0
    cs = 0
    hs = 0
    os_cnt = 0
    n_broken = 0
    b_pen = 0

    x = comp_lo
    while x != np.uint64(0):
        u = _ctz64(x)
        x &= x - np.uint64(1)
        m += atom_mass[u]
        cs += atom_c[u]
        hs += atom_h[u]
        os_cnt += atom_o[u]
        if k >= 1:
            c = bond_cost[u, bp0]
            if c > 0:
                n_broken += 1
                b_pen += c
        if k >= 2:
            c = bond_cost[u, bp1]
            if c > 0:
                n_broken += 1
                b_pen += c
        if k >= 3:
            c = bond_cost[u, bp2]
            if c > 0:
                n_broken += 1
                b_pen += c

    x = comp_hi
    while x != np.uint64(0):
        u = 64 + _ctz64(x)
        x &= x - np.uint64(1)
        m += atom_mass[u]
        cs += atom_c[u]
        hs += atom_h[u]
        os_cnt += atom_o[u]
        if k >= 1:
            c = bond_cost[u, bp0]
            if c > 0:
                n_broken += 1
                b_pen += c
        if k >= 2:
            c = bond_cost[u, bp1]
            if c > 0:
                n_broken += 1
                b_pen += c
        if k >= 3:
            c = bond_cost[u, bp2]
            if c > 0:
                n_broken += 1
                b_pen += c

    return m, cs, hs, os_cnt, n_broken, b_pen


@njit(cache=True)
def enumerate_depth3_fragments_neg(
    n_atoms: int,
    adj_lo: np.ndarray,
    adj_hi: np.ndarray,
    atom_mass: np.ndarray,
    atom_c: np.ndarray,
    atom_h: np.ndarray,
    atom_o: np.ndarray,
    bond_cost: np.ndarray,
    max_frags_cap: int = 350000,
):
    bp = np.full((max_frags_cap, 3), -1, dtype=np.int16)
    k_arr = np.zeros(max_frags_cap, dtype=np.int8)
    mass = np.zeros(max_frags_cap, dtype=np.float64)
    frag_c = np.zeros(max_frags_cap, dtype=np.int16)
    frag_h = np.zeros(max_frags_cap, dtype=np.int16)
    frag_o = np.zeros(max_frags_cap, dtype=np.int16)
    n_broken = np.zeros(max_frags_cap, dtype=np.int8)
    bond_pen = np.zeros(max_frags_cap, dtype=np.int16)
    out_lo = np.zeros(max_frags_cap, dtype=np.uint64)
    out_hi = np.zeros(max_frags_cap, dtype=np.uint64)

    all_lo = np.uint64(0)
    all_hi = np.uint64(0)
    for i in range(n_atoms):
        if i < 64:
            all_lo |= np.uint64(1) << np.uint64(i)
        else:
            all_hi |= np.uint64(1) << np.uint64(i - 64)

    cnt = 0
    overflow = False

    rem_lo, rem_hi = all_lo, all_hi
    while rem_lo != np.uint64(0) or rem_hi != np.uint64(0):
        seed = _ctz64(rem_lo) if rem_lo != np.uint64(0) else 64 + _ctz64(rem_hi)
        clo, chi, blo, bhi, rem_lo, rem_hi = _bfs_component(seed, rem_lo, rem_hi, adj_lo, adj_hi)
        if blo == np.uint64(0) and bhi == np.uint64(0) and (_popcount64(clo) + _popcount64(chi)) >= 2:
            if cnt < max_frags_cap:
                m, cc, hs, oc, nb, bpen = _comp_props_neg(clo, chi, atom_mass, atom_c, atom_h, atom_o, -1, -1, -1, 0, bond_cost)
                k_arr[cnt] = 0
                mass[cnt] = m
                frag_c[cnt] = cc
                frag_h[cnt] = hs
                frag_o[cnt] = oc
                n_broken[cnt] = nb
                bond_pen[cnt] = bpen
                out_lo[cnt] = clo
                out_hi[cnt] = chi
                cnt += 1
            else:
                overflow = True

    ca_lo = np.zeros(n_atoms, dtype=np.uint64)
    ca_hi = np.zeros(n_atoms, dtype=np.uint64)
    cab_lo = np.zeros(n_atoms, dtype=np.uint64)
    cab_hi = np.zeros(n_atoms, dtype=np.uint64)

    for a in range(n_atoms):
        if a < 64:
            ma_lo = np.uint64(1) << np.uint64(a)
            ma_hi = np.uint64(0)
        else:
            ma_lo = np.uint64(0)
            ma_hi = np.uint64(1) << np.uint64(a - 64)

        rem_lo = all_lo & ~ma_lo
        rem_hi = all_hi & ~ma_hi
        n_ca = 0
        while rem_lo != np.uint64(0) or rem_hi != np.uint64(0):
            seed = _ctz64(rem_lo) if rem_lo != np.uint64(0) else 64 + _ctz64(rem_hi)
            clo, chi, blo, bhi, rem_lo, rem_hi = _bfs_component(seed, rem_lo, rem_hi, adj_lo, adj_hi)
            if blo == ma_lo and bhi == ma_hi:
                sz = _popcount64(clo) + _popcount64(chi)
                if sz >= 2:
                    if cnt < max_frags_cap:
                        m, cc, hs, oc, nb, bpen = _comp_props_neg(clo, chi, atom_mass, atom_c, atom_h, atom_o, a, -1, -1, 1, bond_cost)
                        bp[cnt, 0] = a
                        k_arr[cnt] = 1
                        mass[cnt] = m
                        frag_c[cnt] = cc
                        frag_h[cnt] = hs
                        frag_o[cnt] = oc
                        n_broken[cnt] = nb
                        bond_pen[cnt] = bpen
                        out_lo[cnt] = clo
                        out_hi[cnt] = chi
                        cnt += 1
                    else:
                        overflow = True
                if sz >= 3:
                    ca_lo[n_ca] = clo
                    ca_hi[n_ca] = chi
                    n_ca += 1

        for ia in range(n_ca):
            sub_a_lo, sub_a_hi = ca_lo[ia], ca_hi[ia]
            if a < 63:
                gt_lo = ~((np.uint64(1) << np.uint64(a + 1)) - np.uint64(1))
                gt_hi = np.uint64(0xFFFFFFFFFFFFFFFF)
            elif a == 63:
                gt_lo = np.uint64(0)
                gt_hi = np.uint64(0xFFFFFFFFFFFFFFFF)
            else:
                gt_lo = np.uint64(0)
                sh = a + 1 - 64
                gt_hi = np.uint64(0) if sh >= 64 else ~((np.uint64(1) << np.uint64(sh)) - np.uint64(1))

            b_cand_lo = sub_a_lo & gt_lo
            b_cand_hi = sub_a_hi & gt_hi
            while b_cand_lo != np.uint64(0) or b_cand_hi != np.uint64(0):
                if b_cand_lo != np.uint64(0):
                    b = _ctz64(b_cand_lo)
                    b_cand_lo &= b_cand_lo - np.uint64(1)
                    mb_lo = np.uint64(1) << np.uint64(b)
                    mb_hi = np.uint64(0)
                else:
                    b = 64 + _ctz64(b_cand_hi)
                    b_cand_hi &= b_cand_hi - np.uint64(1)
                    mb_lo = np.uint64(0)
                    mb_hi = np.uint64(1) << np.uint64(b - 64)

                mab_lo, mab_hi = ma_lo | mb_lo, ma_hi | mb_hi
                rem2_lo, rem2_hi = sub_a_lo & ~mb_lo, sub_a_hi & ~mb_hi
                n_cab = 0
                while rem2_lo != np.uint64(0) or rem2_hi != np.uint64(0):
                    seed = _ctz64(rem2_lo) if rem2_lo != np.uint64(0) else 64 + _ctz64(rem2_hi)
                    clo, chi, blo, bhi, rem2_lo, rem2_hi = _bfs_component(seed, rem2_lo, rem2_hi, adj_lo, adj_hi)
                    if blo == mab_lo and bhi == mab_hi:
                        sz = _popcount64(clo) + _popcount64(chi)
                        if sz >= 2:
                            if cnt < max_frags_cap:
                                m, cc, hs, oc, nb, bpen = _comp_props_neg(clo, chi, atom_mass, atom_c, atom_h, atom_o, a, b, -1, 2, bond_cost)
                                bp[cnt, 0] = a
                                bp[cnt, 1] = b
                                k_arr[cnt] = 2
                                mass[cnt] = m
                                frag_c[cnt] = cc
                                frag_h[cnt] = hs
                                frag_o[cnt] = oc
                                n_broken[cnt] = nb
                                bond_pen[cnt] = bpen
                                out_lo[cnt] = clo
                                out_hi[cnt] = chi
                                cnt += 1
                            else:
                                overflow = True
                        if sz >= 3:
                            cab_lo[n_cab] = clo
                            cab_hi[n_cab] = chi
                            n_cab += 1

                if n_cab > 0:
                    if b < 63:
                        gt2_lo = ~((np.uint64(1) << np.uint64(b + 1)) - np.uint64(1))
                        gt2_hi = np.uint64(0xFFFFFFFFFFFFFFFF)
                    elif b == 63:
                        gt2_lo = np.uint64(0)
                        gt2_hi = np.uint64(0xFFFFFFFFFFFFFFFF)
                    else:
                        gt2_lo = np.uint64(0)
                        sh2 = b + 1 - 64
                        gt2_hi = np.uint64(0) if sh2 >= 64 else ~((np.uint64(1) << np.uint64(sh2)) - np.uint64(1))

                    for iab in range(n_cab):
                        sub_ab_lo, sub_ab_hi = cab_lo[iab], cab_hi[iab]
                        c_cand_lo = sub_ab_lo & gt2_lo
                        c_cand_hi = sub_ab_hi & gt2_hi
                        while c_cand_lo != np.uint64(0) or c_cand_hi != np.uint64(0):
                            if c_cand_lo != np.uint64(0):
                                c = _ctz64(c_cand_lo)
                                c_cand_lo &= c_cand_lo - np.uint64(1)
                                mc_lo = np.uint64(1) << np.uint64(c)
                                mc_hi = np.uint64(0)
                            else:
                                c = 64 + _ctz64(c_cand_hi)
                                c_cand_hi &= c_cand_hi - np.uint64(1)
                                mc_lo = np.uint64(0)
                                mc_hi = np.uint64(1) << np.uint64(c - 64)

                            mabc_lo, mabc_hi = mab_lo | mc_lo, mab_hi | mc_hi
                            rem3_lo, rem3_hi = sub_ab_lo & ~mc_lo, sub_ab_hi & ~mc_hi
                            while rem3_lo != np.uint64(0) or rem3_hi != np.uint64(0):
                                seed = _ctz64(rem3_lo) if rem3_lo != np.uint64(0) else 64 + _ctz64(rem3_hi)
                                clo, chi, blo, bhi, rem3_lo, rem3_hi = _bfs_component(seed, rem3_lo, rem3_hi, adj_lo, adj_hi)
                                if blo == mabc_lo and bhi == mabc_hi:
                                    if (_popcount64(clo) + _popcount64(chi)) >= 2:
                                        if cnt < max_frags_cap:
                                            m, cc, hs, oc, nb, bpen = _comp_props_neg(
                                                clo, chi, atom_mass, atom_c, atom_h, atom_o, a, b, c, 3, bond_cost
                                            )
                                            bp[cnt, 0] = a
                                            bp[cnt, 1] = b
                                            bp[cnt, 2] = c
                                            k_arr[cnt] = 3
                                            mass[cnt] = m
                                            frag_c[cnt] = cc
                                            frag_h[cnt] = hs
                                            frag_o[cnt] = oc
                                            n_broken[cnt] = nb
                                            bond_pen[cnt] = bpen
                                            out_lo[cnt] = clo
                                            out_hi[cnt] = chi
                                            cnt += 1
                                        else:
                                            overflow = True

    return (
        bp[:cnt],
        k_arr[:cnt],
        mass[:cnt],
        frag_c[:cnt],
        frag_h[:cnt],
        frag_o[:cnt],
        n_broken[:cnt],
        bond_pen[:cnt],
        out_lo[:cnt],
        out_hi[:cnt],
        overflow,
    )


@njit(cache=True)
def match_peaks_to_fragments_neg(
    peak_mz: np.ndarray,
    mass: np.ndarray,
    frag_c: np.ndarray,
    frag_h: np.ndarray,
    frag_o: np.ndarray,
    k_arr: np.ndarray,
    bond_pen: np.ndarray,
    total_hs: int,
    allow_losses: bool,
    tol_da: float,
    tol_ppm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match observed negative-mode peaks to depth-<=3 fragments under exact TrainableGLACIER negative-mode mass rules."""
    n_peaks = len(peak_mz)
    n_frags = len(mass)
    best_idx = np.full(n_peaks, -1, dtype=np.int32)
    best_kind = np.full(n_peaks, -1, dtype=np.int8)
    best_err = np.full(n_peaks, 1e9, dtype=np.float64)

    if n_peaks == 0 or n_frags == 0:
        return best_idx, best_kind, best_err

    order = np.argsort(mass)
    s_mass = mass[order]
    # Lower shift reaches -6*H - H + e - CO2 (~ -51.05 Da); upper reaches +6*H + e (~ +6.05 Da)
    lo_margin = 53.0 if allow_losses else 8.5
    hi_margin = 7.5
    n_sk = 6 if allow_losses else 2

    for pi in range(n_peaks):
        pmz = peak_mz[pi]
        tol = tol_da if (tol_ppm <= 0.0) else max(tol_da, tol_ppm * 1e-6 * pmz)
        idx_l = np.searchsorted(s_mass, pmz - hi_margin, side="left")
        idx_r = np.searchsorted(s_mass, pmz + lo_margin, side="right")

        b_sc = 1e18
        b_f = -1
        b_k = -1
        b_e = 1e9

        for pos in range(idx_l, idx_r):
            fi = order[pos]
            fm = s_mass[pos]
            fc = int(frag_c[fi])
            fh = int(frag_h[fi])
            fo = int(frag_o[fi])
            max_rem = fh if fh < MAX_BROKEN_BONDS else MAX_BROKEN_BONDS
            rem_h = total_hs - fh
            max_add = rem_h if rem_h < MAX_BROKEN_BONDS else MAX_BROKEN_BONDS
            base_sc = float(int(k_arr[fi]) * 100 + int(bond_pen[fi]) * 4)

            for sk in range(n_sk):
                if sk == 0:
                    sh = DEPROT_SHIFT
                    min_h = 1
                    extra_sc = 0.0
                elif sk == 1:
                    sh = RADICAL_NEG_SHIFT
                    min_h = 0
                    extra_sc = 1.0
                elif sk == 2:
                    if fo < 1:
                        continue
                    sh = DEPROT_SHIFT - H2O_MASS
                    min_h = 3
                    extra_sc = 5.0
                elif sk == 3:
                    if fo < 2:
                        continue
                    sh = DEPROT_SHIFT - H2O2_MASS
                    min_h = 5
                    extra_sc = 10.0
                elif sk == 4:
                    if fc < 1 or fo < 2:
                        continue
                    sh = DEPROT_SHIFT - CO2_MASS
                    min_h = 1
                    extra_sc = 4.0
                else:
                    if fc < 1 or fo < 1:
                        continue
                    sh = DEPROT_SHIFT - CO_MASS
                    min_h = 1
                    extra_sc = 5.0

                delta = pmz - fm - sh
                dh = int(round(delta / H_MASS))
                if dh < -max_rem or dh > max_add:
                    continue
                if min_h > 0 and (fh + dh) < min_h:
                    continue
                cand_m = fm + dh * H_MASS + sh
                if cand_m < 1.0:
                    continue
                err = abs(cand_m - pmz)
                if err <= tol:
                    sc = base_sc + extra_sc + float(abs(dh) * 2) + err * 100.0
                    if sc < b_sc:
                        b_sc = sc
                        b_f = fi
                        b_k = sk
                        b_e = err

        best_idx[pi] = b_f
        best_kind[pi] = b_k
        best_err[pi] = b_e

    return best_idx, best_kind, best_err


def _mol_graph_arrays_neg(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    table = gchem.AtomTable(smiles)
    n = mol.GetNumAtoms()
    adj_lo = np.zeros(n, dtype=np.uint64)
    adj_hi = np.zeros(n, dtype=np.uint64)
    bond_cost = np.zeros((n, n), dtype=np.int16)

    for b in mol.GetBonds():
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        if v < 64:
            adj_lo[u] |= np.uint64(1) << np.uint64(v)
        else:
            adj_hi[u] |= np.uint64(1) << np.uint64(v - 64)
        if u < 64:
            adj_lo[v] |= np.uint64(1) << np.uint64(u)
        else:
            adj_hi[v] |= np.uint64(1) << np.uint64(u - 64)

        bt = b.GetBondType()
        in_ring = b.IsInRing()
        su, sv = table.atom_symbols[u], table.atom_symbols[v]
        hetero = (su != "C") or (sv != "C")
        if b.GetIsAromatic():
            cost = 5
        elif bt == Chem.rdchem.BondType.TRIPLE:
            cost = 6
        elif bt == Chem.rdchem.BondType.DOUBLE:
            cost = 5 if in_ring else 4
        else:
            if hetero:
                cost = 2 if in_ring else 1
            else:
                cost = 3 if in_ring else 2
        bond_cost[u, v] = cost
        bond_cost[v, u] = cost

    atom_mass = np.asarray(table.atom_weights_h, dtype=np.float64)
    atom_c = np.array([1 if s == "C" else 0 for s in table.atom_symbols], dtype=np.int16)
    atom_h = np.asarray(table.atom_hs, dtype=np.int16)
    atom_o = np.array([1 if s == "O" else 0 for s in table.atom_symbols], dtype=np.int16)
    total_hs = int(table.total_hs)
    return n, adj_lo, adj_hi, atom_mass, atom_c, atom_h, atom_o, bond_cost, total_hs


def _label_chunk(tasks: list[tuple]) -> list[dict]:
    out = []
    for smiles, spec_items, tol_da, tol_ppm, max_bp in tasks:
        n, adj_lo, adj_hi, atom_mass, atom_c, atom_h, atom_o, bond_cost, total_hs = _mol_graph_arrays_neg(smiles)
        bp, k_arr, mass, frag_c, frag_h, frag_o, _, bond_pen, _, _, overflow = enumerate_depth3_fragments_neg(
            n, adj_lo, adj_hi, atom_mass, atom_c, atom_h, atom_o, bond_cost
        )
        for row_idx, pmz, ad, rmz, rit in spec_items:
            if len(rmz) == 0:
                continue
            tot_it = float(rit.sum())
            if tot_it <= 0.0:
                continue
            # Match with all 4 negative neutral losses (H2O, 2H2O, CO2, CO)
            b_idx, b_kind, _ = match_peaks_to_fragments_neg(
                rmz, mass, frag_c, frag_h, frag_o, k_arr, bond_pen, total_hs, True, tol_da, tol_ppm
            )
            # Also compute base-only (no neutral losses) explained intensity for diagnostic ceiling!
            b_base_idx, _, _ = match_peaks_to_fragments_neg(
                rmz, mass, frag_c, frag_h, frag_o, k_arr, bond_pen, total_hs, False, tol_da, tol_ppm
            )
            cov_base = float(rit[b_base_idx >= 0].sum() / tot_it)

            bp_inten: dict[tuple[int, ...], float] = {(): 0.0}
            matched_it = 0.0
            n_matched = 0
            n_loss = 0
            n_co2_co = 0
            for pi in range(len(rmz)):
                fi = int(b_idx[pi])
                if fi >= 0:
                    n_matched += 1
                    matched_it += float(rit[pi])
                    sk = int(b_kind[pi])
                    if sk >= 2:
                        n_loss += 1
                    if sk >= 4:
                        n_co2_co += 1
                    kk = int(k_arr[fi])
                    key = () if kk == 0 else tuple(int(bp[fi, j]) for j in range(kk))
                    bp_inten[key] = bp_inten.get(key, 0.0) + float(rit[pi])

            non_root = [(k, v) for k, v in bp_inten.items() if len(k) > 0]
            non_root.sort(key=lambda kv: (-kv[1], len(kv[0]), kv[0]))
            selected_bps = [()] + [k for k, _ in non_root[: max_bp - 1]]
            bp_cards = [len(k) for k in selected_bps]
            tot_matched = max(matched_it, 1e-12)
            bp_weights = [
                max(1, min(255, int(round(255.0 * bp_inten.get(k, 0.0) / tot_matched))))
                for k in selected_bps
            ]
            bp_atoms = [a for k in selected_bps for a in k]

            out.append({
                "row_idx": int(row_idx),
                "n_atoms": int(n),
                "n_depth3_frags": int(len(k_arr)),
                "overflow": bool(overflow),
                "n_peaks_full": int(len(rmz)),
                "n_matched_full": int(n_matched),
                "n_loss_matched": int(n_loss),
                "n_co2_co_matched": int(n_co2_co),
                "n_bp_targets": int(len(selected_bps)),
                "cov_base_depth3": cov_base,
                "cov_ext_depth3": float(matched_it / tot_it),
                "bp_cards": bp_cards,
                "bp_atoms": bp_atoms,
                "bp_weights": bp_weights,
            })
    return out


def build_labels(table_dir: Path, out_dir: Path, processes: int = 24, max_bp: int = 200) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with lock(out_dir):
        C.log(f"Loading negative training table from {table_dir}...")
        df = pd.read_parquet(table_dir / "spectra.parquet")
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        assert set(df["split"].unique()) <= {"train", "val"}, "Unexpected split in spectra.parquet!"

        # Warm up Numba JIT once before spawning workers
        _mol = _mol_graph_arrays_neg("O=C(O)c1ccccc1O")
        _en = enumerate_depth3_fragments_neg(_mol[0], _mol[1], _mol[2], _mol[3], _mol[4], _mol[5], _mol[6], _mol[7])
        match_peaks_to_fragments_neg(
            np.array([93.0346, 137.0244], dtype=np.float64),
            _en[2], _en[3], _en[4], _en[5], _en[1], _en[7], _mol[8], True, C.TOL_DA, C.TOL_PPM
        )

        C.log(f"Grouping {len(df):,} negative spectra across {df['glacier_smiles'].nunique():,} unique structures...")
        by_smi: dict[str, list[tuple]] = {}
        smis = df["glacier_smiles"].tolist()
        pmzs = df["precursor_mz"].to_numpy(dtype=np.float64)
        adds = df["adduct"].astype(str).tolist()
        for r in range(len(df)):
            a, b = int(offsets[r]), int(offsets[r + 1])
            rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
            rit = np.asarray(peaks_it[a:b], dtype=np.float64)
            by_smi.setdefault(smis[r], []).append((r, float(pmzs[r]), adds[r], rmz, rit))

        tasks = [(s, items, C.TOL_DA, C.TOL_PPM, max_bp) for s, items in sorted(by_smi.items())]
        chunk = max(1, (len(tasks) + processes * 16 - 1) // (processes * 16))
        chunks = [tasks[i : i + chunk] for i in range(0, len(tasks), chunk)]
        C.log(f"Labelling {len(tasks):,} molecules ({len(df):,} spectra) across {processes} CPU workers...")

        rows = []
        done_chunks = 0
        t_last = time.time()
        if processes <= 1 or len(chunks) == 1:
            for ch in chunks:
                rows.extend(_label_chunk(ch))
        else:
            with get_context("spawn").Pool(processes) as pool:
                for res in pool.imap_unordered(_label_chunk, chunks, chunksize=1):
                    rows.extend(res)
                    done_chunks += 1
                    if time.time() - t_last >= 15.0 or done_chunks == len(chunks):
                        C.log(f"  progress: {done_chunks}/{len(chunks)} chunks ({len(rows):,} spectra labelled, {time.time() - t0:.1f}s)")
                        t_last = time.time()

        ldf = pd.DataFrame(rows).sort_values("row_idx").reset_index(drop=True)

        # Write compact labels parquet for Stage 2 training
        compact_cols = ["row_idx", "bp_cards", "bp_atoms", "bp_weights", "cov_base_depth3", "cov_ext_depth3", "n_bp_targets"]
        lab_path = out_dir / "labels.parquet"
        pq.write_table(pa.Table.from_pandas(ldf[compact_cols], preserve_index=False), lab_path, compression="zstd")

        # Compute detailed explained-intensity ceiling diagnostics
        joined = ldf.merge(
            df[["adduct", "instrument_class", "cho_only", "is_glycoside", "split"]].reset_index().rename(columns={"index": "row_idx"}),
            on="row_idx",
            how="left",
        )
        summary = {
            "overall": {
                "n_spectra": int(len(joined)),
                "overflows": int(joined["overflow"].sum()),
                "mean_cov_base": round(float(joined["cov_base_depth3"].mean()), 5),
                "mean_cov_ext_4losses": round(float(joined["cov_ext_depth3"].mean()), 5),
                "loss_gain_pp": round(100.0 * float((joined["cov_ext_depth3"] - joined["cov_base_depth3"]).mean()), 2),
                "mean_n_bp_targets": round(float(joined["n_bp_targets"].mean()), 2),
                "mean_n_loss_peaks": round(float(joined["n_loss_matched"].mean()), 2),
                "mean_n_co2_co_peaks": round(float(joined["n_co2_co_matched"].mean()), 2),
            },
            "by_adduct": {},
            "by_instrument": {},
            "cho_only": {
                "n_spectra": int(joined["cho_only"].sum()),
                "mean_cov_base": round(float(joined.loc[joined["cho_only"], "cov_base_depth3"].mean()), 5),
                "mean_cov_ext_4losses": round(float(joined.loc[joined["cho_only"], "cov_ext_depth3"].mean()), 5),
            },
            "glycoside": {
                "n_spectra": int(joined["is_glycoside"].sum()),
                "mean_cov_base": round(float(joined.loc[joined["is_glycoside"], "cov_base_depth3"].mean()), 5) if joined["is_glycoside"].any() else None,
                "mean_cov_ext_4losses": round(float(joined.loc[joined["is_glycoside"], "cov_ext_depth3"].mean()), 5) if joined["is_glycoside"].any() else None,
            },
        }
        for ad, g in joined.groupby("adduct"):
            summary["by_adduct"][str(ad)] = {
                "n_spectra": int(len(g)),
                "mean_cov_base": round(float(g["cov_base_depth3"].mean()), 5),
                "mean_cov_ext_4losses": round(float(g["cov_ext_depth3"].mean()), 5),
            }
        for inst, g in joined.groupby("instrument_class"):
            summary["by_instrument"][str(inst)] = {
                "n_spectra": int(len(g)),
                "mean_cov_base": round(float(g["cov_base_depth3"].mean()), 5),
                "mean_cov_ext_4losses": round(float(g["cov_ext_depth3"].mean()), 5),
            }

        rec = {
            "what": "Experiment 3 negative-mode exact depth-<=3 MAGMa breakpoint labels (train + val only)",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": C.git_commit(),
            "losses": list(C.NEG_LOSSES),
            "labels_path": C.shown(lab_path),
            "labels_bytes": int(lab_path.stat().st_size),
            "labels_sha256": C.sha256_file(lab_path),
            "summary": summary,
            "seconds": round(time.time() - t0, 1),
        }
        C.write_json(rec, out_dir / "record.json")
        C.log(f"Done in {rec['seconds']} s -> {C.shown(lab_path)} ({lab_path.stat().st_size / 1e6:.2f} MB)")
        C.log(f"Explained-intensity ceiling summary:\n{json.dumps(summary, indent=2)}")
        return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default=str(C.TABLE_DIR))
    ap.add_argument("--out", default=str(C.STAGE2_DIR / "labels"))
    ap.add_argument("--processes", type=int, default=min(24, max(1, os.cpu_count() or 4)))
    ap.add_argument("--max-bp", type=int, default=200)
    args = ap.parse_args()
    build_labels(Path(args.table), Path(args.out), processes=args.processes, max_bp=args.max_bp)


if __name__ == "__main__":
    main()
