"""Stage 2 exact depth-<=3 MAGMa breakpoint enumerator, 1,000-spectrum pilot, and targeted label builder.

Exact graph-theoretic property of GLACIER's fragment step (`pipeline/glacier/_dag.py`, `MAX_TREE_DEPTH = 3`):
A connected induced subgraph C of molecule graph G (|C| >= 2) is produced by `breakpoints_to_patterns(S, A)`
for some breakpoint set S with |S| <= 3 IF AND ONLY IF its external neighborhood N(C) satisfies |N(C)| <= 3,
in which case S = N(C) is the unique minimum-cardinality breakpoint set generating C.

This script:
1. Enumerates EVERY connected component C (|C| >= 2, |N(C)| <= 3) per molecule in Numba using two uint64
   bitmasks (exact for all molecules up to 100 heavy atoms, with zero duplicates via the N(C) == S test and
   exact connected-component pruning for k = 3).
2. Matches observed peaks (both term_peaks and full_cleaned_peaks, at both 10 mDa/15 ppm and tight 4 mDa)
   against physically valid fragment masses (exact match to `TrainableGLACIER._compute_masses_and_valid`:
   H-shifts in [-min(frag_hs, 6), +min(total_hs - frag_hs, 6)], proton + radical shifts, and optional
   `-H2O` / `-2H2O` shifts), ranking competing fragments by MAGMa bond-break score, breakpoint cardinality,
   |H-shift|, and mass error.
3. `--mode pilot`: Mandatory 1,000-spectrum Stage 2 pilot (simulator-timstof.md §9) comparing:
   - Published GLACIER's frozen 200 predicted breakpoint slots (base vs +H2O/2H2O),
   - Exhaustive depth-<=3 MAGMa fragments (base vs +H2O/2H2O),
   - Top-200-slot oracle MAGMa breakpoints (base vs +H2O/2H2O),
   reporting exact labelling speed (ms/mol, ms/spectrum), serialized disk footprint (KB/spectrum),
   peak-count / breakpoint-count distributions for timsTOF vs public libraries, and reachable Stage 2 headroom.
4. `--mode build`: Builds compressed Stage 2 breakpoint labels (`labels.parquet`) for a targeted subset of
   strictly `split in {"train", "val"}` rows (zero gate leakage).

Usage:
  .venv/bin/python -I pipeline/results/simulator_timstof/scripts/stage2_label.py --mode pilot
  .venv/bin/python -I pipeline/results/simulator_timstof/scripts/stage2_label.py --mode build --out build/simulator_timstof/stage2/labels
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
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

import common as C  # noqa: E402
from pipeline.glacier import _chem as gchem  # noqa: E402
from pipeline.glacier.timstof import LOSSES, TrainableGLACIER, features_of, prepare  # noqa: E402
from pipeline.paths import lock  # noqa: E402

RDLogger.DisableLog("rdApp.*")

H_MASS = float(gchem.ELEMENT_TO_MASS["H"])
O_MASS = float(gchem.ELEMENT_TO_MASS["O"])
PROTON_SHIFT = float(gchem.ion2mass["[M+H]+"])
RADICAL_SHIFT = float(-gchem.ELECTRON_MASS)
H2O_MASS = float(LOSSES["H2O"][0])
H2O2_MASS = float(LOSSES["2H2O"][0])
MAX_BROKEN_BONDS = 6


# ------------------------------------------------------------------------------------------------ Numba bitmask engine


@njit(cache=True)
def _popcount64(x: np.uint64) -> int:
    # SWAR 64-bit popcount (portable across all Numba/LLVM targets)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def _ctz64(x: np.uint64) -> int:
    # Count trailing zeros for nonzero uint64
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
def _bfs_component(
    seed: int,
    rem_lo: np.uint64,
    rem_hi: np.uint64,
    adj_lo: np.ndarray,
    adj_hi: np.ndarray,
) -> tuple[np.uint64, np.uint64, np.uint64, np.uint64, np.uint64, np.uint64]:
    """Expand one connected component inside `rem` starting at `seed`.

    Returns `(comp_lo, comp_hi, bnd_lo, bnd_hi, new_rem_lo, new_rem_hi)` where `bnd = N(comp)` in full graph G.
    """
    if seed < 64:
        b_lo = np.uint64(1) << np.uint64(seed)
        b_hi = np.uint64(0)
    else:
        b_lo = np.uint64(0)
        b_hi = np.uint64(1) << np.uint64(seed - 64)
    comp_lo = b_lo
    comp_hi = b_hi
    front_lo = b_lo
    front_hi = b_hi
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
            al = adj_lo[u]
            ah = adj_hi[u]
            nbr_lo |= al
            nbr_hi |= ah
            nxt_lo |= al & rem_lo
            nxt_hi |= ah & rem_hi
        f = front_hi
        while f != np.uint64(0):
            u = 64 + _ctz64(f)
            f &= f - np.uint64(1)
            al = adj_lo[u]
            ah = adj_hi[u]
            nbr_lo |= al
            nbr_hi |= ah
            nxt_lo |= al & rem_lo
            nxt_hi |= ah & rem_hi
        rem_lo &= ~nxt_lo
        rem_hi &= ~nxt_hi
        comp_lo |= nxt_lo
        comp_hi |= nxt_hi
        front_lo = nxt_lo
        front_hi = nxt_hi

    bnd_lo = nbr_lo & ~comp_lo
    bnd_hi = nbr_hi & ~comp_hi
    return comp_lo, comp_hi, bnd_lo, bnd_hi, rem_lo, rem_hi


@njit(cache=True)
def _comp_props(
    comp_lo: np.uint64,
    comp_hi: np.uint64,
    atom_mass: np.ndarray,
    atom_h: np.ndarray,
    atom_o: np.ndarray,
    bp0: int,
    bp1: int,
    bp2: int,
    k: int,
    bond_cost: np.ndarray,
) -> tuple[float, int, int, int, int]:
    """Compute fragment neutral mass, H count, O count, broken bond count, and MAGMa bond penalty."""
    m = 0.0
    hs = 0
    os_cnt = 0
    n_broken = 0
    b_pen = 0

    x = comp_lo
    while x != np.uint64(0):
        u = _ctz64(x)
        x &= x - np.uint64(1)
        m += atom_mass[u]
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

    return m, hs, os_cnt, n_broken, b_pen


@njit(cache=True)
def enumerate_depth3_fragments(
    n_atoms: int,
    adj_lo: np.ndarray,
    adj_hi: np.ndarray,
    atom_mass: np.ndarray,
    atom_h: np.ndarray,
    atom_o: np.ndarray,
    bond_cost: np.ndarray,
    max_frags_cap: int = 350000,
):
    """Enumerate EVERY distinct connected component C of G with |C| >= 2 and |N(C)| <= 3.

    Emits each component EXACTLY ONCE at its unique minimal breakpoint set S = N(C) using exact
    connected-component pruning at k=2 and k=3.
    Returns arrays (truncated only if > max_frags_cap, with `overflow` flag):
      bp: (F, 3) int16 (-1 for unused slots)
      k_arr: (F,) int8
      mass: (F,) float64
      frag_h: (F,) int16
      frag_o: (F,) int16
      n_broken: (F,) int8
      bond_pen: (F,) int16
      comp_lo: (F,) uint64
      comp_hi: (F,) uint64
      overflow: bool
    """
    bp = np.full((max_frags_cap, 3), -1, dtype=np.int16)
    k_arr = np.zeros(max_frags_cap, dtype=np.int8)
    mass = np.zeros(max_frags_cap, dtype=np.float64)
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

    # k = 0: intact connected components (normally 1)
    rem_lo, rem_hi = all_lo, all_hi
    while rem_lo != np.uint64(0) or rem_hi != np.uint64(0):
        seed = _ctz64(rem_lo) if rem_lo != np.uint64(0) else 64 + _ctz64(rem_hi)
        clo, chi, blo, bhi, rem_lo, rem_hi = _bfs_component(seed, rem_lo, rem_hi, adj_lo, adj_hi)
        if blo == np.uint64(0) and bhi == np.uint64(0) and (_popcount64(clo) + _popcount64(chi)) >= 2:
            if cnt < max_frags_cap:
                m, hs, oc, nb, bpen = _comp_props(clo, chi, atom_mass, atom_h, atom_o, -1, -1, -1, 0, bond_cost)
                k_arr[cnt] = 0
                mass[cnt] = m
                frag_h[cnt] = hs
                frag_o[cnt] = oc
                n_broken[cnt] = nb
                bond_pen[cnt] = bpen
                out_lo[cnt] = clo
                out_hi[cnt] = chi
                cnt += 1
            else:
                overflow = True

    # Scratch arrays for components of G \ {a} and G \ {a, b}
    ca_lo = np.zeros(n_atoms, dtype=np.uint64)
    ca_hi = np.zeros(n_atoms, dtype=np.uint64)
    cab_lo = np.zeros(n_atoms, dtype=np.uint64)
    cab_hi = np.zeros(n_atoms, dtype=np.uint64)

    # k = 1, 2, 3 with exact nested component pruning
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
                        m, hs, oc, nb, bpen = _comp_props(clo, chi, atom_mass, atom_h, atom_o, a, -1, -1, 1, bond_cost)
                        bp[cnt, 0] = a
                        k_arr[cnt] = 1
                        mass[cnt] = m
                        frag_h[cnt] = hs
                        frag_o[cnt] = oc
                        n_broken[cnt] = nb
                        bond_pen[cnt] = bpen
                        out_lo[cnt] = clo
                        out_hi[cnt] = chi
                        cnt += 1
                    else:
                        overflow = True
                # Only components of G\{a} touching `a` and having >= 3 atoms can split further into size>=2 with b in C_a
                if sz >= 3:
                    ca_lo[n_ca] = clo
                    ca_hi[n_ca] = chi
                    n_ca += 1

        # k = 2 and k = 3: b must lie in a component C_a of G\{a} that touches a, with b > a
        for ia in range(n_ca):
            sub_a_lo = ca_lo[ia]
            sub_a_hi = ca_hi[ia]
            # Iterate b in C_a with b > a
            # Mask out bits <= a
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

                mab_lo = ma_lo | mb_lo
                mab_hi = ma_hi | mb_hi
                rem2_lo = sub_a_lo & ~mb_lo
                rem2_hi = sub_a_hi & ~mb_hi
                n_cab = 0
                while rem2_lo != np.uint64(0) or rem2_hi != np.uint64(0):
                    seed = _ctz64(rem2_lo) if rem2_lo != np.uint64(0) else 64 + _ctz64(rem2_hi)
                    clo, chi, blo, bhi, rem2_lo, rem2_hi = _bfs_component(seed, rem2_lo, rem2_hi, adj_lo, adj_hi)
                    if blo == mab_lo and bhi == mab_hi:
                        sz = _popcount64(clo) + _popcount64(chi)
                        if sz >= 2:
                            if cnt < max_frags_cap:
                                m, hs, oc, nb, bpen = _comp_props(
                                    clo, chi, atom_mass, atom_h, atom_o, a, b, -1, 2, bond_cost
                                )
                                bp[cnt, 0] = a
                                bp[cnt, 1] = b
                                k_arr[cnt] = 2
                                mass[cnt] = m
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

                # k = 3: c must lie in a component C_ab of G\{a, b} that touches both a and b, with c > b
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
                        sub_ab_lo = cab_lo[iab]
                        sub_ab_hi = cab_hi[iab]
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

                            mabc_lo = mab_lo | mc_lo
                            mabc_hi = mab_hi | mc_hi
                            rem3_lo = sub_ab_lo & ~mc_lo
                            rem3_hi = sub_ab_hi & ~mc_hi
                            while rem3_lo != np.uint64(0) or rem3_hi != np.uint64(0):
                                seed = _ctz64(rem3_lo) if rem3_lo != np.uint64(0) else 64 + _ctz64(rem3_hi)
                                clo, chi, blo, bhi, rem3_lo, rem3_hi = _bfs_component(
                                    seed, rem3_lo, rem3_hi, adj_lo, adj_hi
                                )
                                if blo == mabc_lo and bhi == mabc_hi:
                                    if (_popcount64(clo) + _popcount64(chi)) >= 2:
                                        if cnt < max_frags_cap:
                                            m, hs, oc, nb, bpen = _comp_props(
                                                clo, chi, atom_mass, atom_h, atom_o, a, b, c, 3, bond_cost
                                            )
                                            bp[cnt, 0] = a
                                            bp[cnt, 1] = b
                                            bp[cnt, 2] = c
                                            k_arr[cnt] = 3
                                            mass[cnt] = m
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
        frag_h[:cnt],
        frag_o[:cnt],
        n_broken[:cnt],
        bond_pen[:cnt],
        out_lo[:cnt],
        out_hi[:cnt],
        overflow,
    )


@njit(cache=True)
def match_peaks_to_fragments(
    peak_mz: np.ndarray,
    mass: np.ndarray,
    frag_h: np.ndarray,
    frag_o: np.ndarray,
    k_arr: np.ndarray,
    bond_pen: np.ndarray,
    total_hs: int,
    allow_water: bool,
    tol_da: float,
    tol_ppm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each peak in `peak_mz`, find the best explaining depth-<=3 fragment index.

    Masses checked match `TrainableGLACIER._compute_masses_and_valid` exactly:
      - Base shifts (shift_kind 0 = [M+H]+, 1 = radical [M]+.):
          dh in [-min(frag_h, 6), +min(total_hs - frag_h, 6)]
      - Optional water shifts (shift_kind 2 = -H2O, 3 = -2H2O, valid iff frag_o >= w and frag_h + dh >= 2*w)
    Score minimized: (k * 100 + bond_pen * 4 + water_pen * 3 + abs(dh) * 2 + is_radical) + mass_err_tiebreak.
    Returns `(best_frag_idx, best_shift_kind, best_mass_err)` with `-1` where unmatched.
    """
    n_peaks = len(peak_mz)
    n_frags = len(mass)
    best_idx = np.full(n_peaks, -1, dtype=np.int32)
    best_kind = np.full(n_peaks, -1, dtype=np.int8)
    best_err = np.full(n_peaks, 1e9, dtype=np.float64)
    best_score = np.full(n_peaks, 1e18, dtype=np.float64)

    if n_peaks == 0 or n_frags == 0:
        return best_idx, best_kind, best_err

    # Sort fragments by neutral mass so we can binary-search a narrow mass window for each peak!
    # Max mass shift from neutral mass:
    #   upper: +6*H + PROTON_SHIFT (~ +7.06 Da)
    #   lower: -6*H - 2*H2O + PROTON_SHIFT (~ -41.1 Da with water, ~ -6.1 Da without water)
    order = np.argsort(mass)
    s_mass = mass[order]
    lo_margin = 43.0 if allow_water else 8.0
    hi_margin = 8.5

    for pi in range(n_peaks):
        pmz = peak_mz[pi]
        tol = tol_da if (tol_ppm <= 0.0) else max(tol_da, tol_ppm * 1e-6 * pmz)
        # Binary search s_mass in [pmz - hi_margin, pmz + lo_margin]
        # Wait: frag_mass + shift == pmz => frag_mass == pmz - shift.
        # shift in [-41.1, +7.1] => frag_mass in [pmz - 7.1, pmz + 41.1]
        m_lo = pmz - hi_margin
        m_hi = pmz + lo_margin
        idx_l = np.searchsorted(s_mass, m_lo, side="left")
        idx_r = np.searchsorted(s_mass, m_hi, side="right")

        b_sc = 1e18
        b_f = -1
        b_k = -1
        b_e = 1e9

        for pos in range(idx_l, idx_r):
            fi = order[pos]
            fm = s_mass[pos]
            fh = int(frag_h[fi])
            fo = int(frag_o[fi])
            max_rem = fh if fh < MAX_BROKEN_BONDS else MAX_BROKEN_BONDS
            rem_h = total_hs - fh
            max_add = rem_h if rem_h < MAX_BROKEN_BONDS else MAX_BROKEN_BONDS
            base_sc = float(int(k_arr[fi]) * 100 + int(bond_pen[fi]) * 4)

            # Check shift 0 ([M+H]+) and shift 1 (radical)
            # Solve fm + dh * H_MASS + shift ≈ pmz -> nearest integer dh
            for sk in range(4 if allow_water else 2):
                if sk == 0:
                    sh = PROTON_SHIFT
                    w_req = 0
                    extra_sc = 0.0
                elif sk == 1:
                    sh = RADICAL_SHIFT
                    w_req = 0
                    extra_sc = 1.0
                elif sk == 2:
                    if fo < 1:
                        continue
                    sh = PROTON_SHIFT - H2O_MASS
                    w_req = 1
                    extra_sc = 6.0
                else:
                    if fo < 2:
                        continue
                    sh = PROTON_SHIFT - H2O2_MASS
                    w_req = 2
                    extra_sc = 12.0

                delta = pmz - fm - sh
                dh = int(round(delta / H_MASS))
                if dh < -max_rem or dh > max_add:
                    continue
                if w_req > 0 and (fh + dh) < 2 * w_req:
                    continue
                cand_m = fm + dh * H_MASS + sh
                if cand_m <= 0.0:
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
        best_score[pi] = b_sc

    return best_idx, best_kind, best_err


def _mol_graph_arrays(smiles: str):
    """Build exact Numba arrays for a canonical GLACIER SMILES matching `AtomTable`."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    table = gchem.AtomTable(smiles)
    n = mol.GetNumAtoms()
    adj_lo = np.zeros(n, dtype=np.uint64)
    adj_hi = np.zeros(n, dtype=np.uint64)
    bond_cost = np.zeros((n, n), dtype=np.int16)

    ring_info = mol.GetRingInfo()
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

        # Standard MAGMa-style bond dissociation heuristic (heteroatom single < C-C single < ring < double/arom < triple)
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
    atom_h = np.asarray(table.atom_hs, dtype=np.int16)
    atom_o = np.array([1 if s == "O" else 0 for s in table.atom_symbols], dtype=np.int16)
    total_hs = int(table.total_hs)
    return n, adj_lo, adj_hi, atom_mass, atom_h, atom_o, bond_cost, total_hs


def _collect_all_valid_masses(
    mass: np.ndarray,
    frag_h: np.ndarray,
    frag_o: np.ndarray,
    total_hs: int,
    allow_water: bool,
    sel_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Return sorted unique physically valid fragment masses for a set of fragments (for exact cosine ceiling)."""
    if sel_indices is not None:
        if len(sel_indices) == 0:
            return np.zeros(0, dtype=np.float64)
        mass = mass[sel_indices]
        frag_h = frag_h[sel_indices]
        frag_o = frag_o[sel_indices]
    if len(mass) == 0:
        return np.zeros(0, dtype=np.float64)
    dh = np.arange(-MAX_BROKEN_BONDS, MAX_BROKEN_BONDS + 1, dtype=np.int16)
    max_rem = np.minimum(frag_h, MAX_BROKEN_BONDS)[:, None]
    max_add = np.minimum(total_hs - frag_h, MAX_BROKEN_BONDS)[:, None]
    ok_dh = (dh[None, :] >= -max_rem) & (dh[None, :] <= max_add)
    base_m = mass[:, None] + dh[None, :].astype(np.float64) * H_MASS

    parts = []
    m0 = base_m + PROTON_SHIFT
    parts.append(m0[ok_dh & (m0 > 0)])
    m1 = base_m + RADICAL_SHIFT
    parts.append(m1[ok_dh & (m1 > 0)])
    if allow_water:
        ok_w1 = ok_dh & (frag_o[:, None] >= 1) & ((frag_h[:, None] + dh[None, :]) >= 2)
        mw1 = base_m + (PROTON_SHIFT - H2O_MASS)
        parts.append(mw1[ok_w1 & (mw1 > 0)])
        ok_w2 = ok_dh & (frag_o[:, None] >= 2) & ((frag_h[:, None] + dh[None, :]) >= 4)
        mw2 = base_m + (PROTON_SHIFT - H2O2_MASS)
        parts.append(mw2[ok_w2 & (mw2 > 0)])
    cat = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)
    return np.sort(np.unique(cat)) if len(cat) else np.zeros(0, dtype=np.float64)


# ------------------------------------------------------------------------------------------------ worker for molecules


def _label_molecule_group(task: tuple) -> tuple[list[dict], dict]:
    """Enumerate depth-<=3 fragments once for one molecule and label all its spectra."""
    smiles, spec_items, allow_water, tol_da, tol_ppm, max_bp, compute_ceilings = task
    t0 = time.perf_counter()
    n, adj_lo, adj_hi, atom_mass, atom_h, atom_o, bond_cost, total_hs = _mol_graph_arrays(smiles)
    bp, k_arr, mass, frag_h, frag_o, n_broken, bond_pen, _, _, overflow = enumerate_depth3_fragments(
        n, adj_lo, adj_hi, atom_mass, atom_h, atom_o, bond_cost
    )
    t_enum = time.perf_counter() - t0

    # For pilot ceiling diagnostics, compute unique valid masses once per molecule (if requested)
    all_m_base = _collect_all_valid_masses(mass, frag_h, frag_o, total_hs, allow_water=False) if compute_ceilings else None
    all_m_water = _collect_all_valid_masses(mass, frag_h, frag_o, total_hs, allow_water=True) if compute_ceilings else None

    # Map each unique breakpoint tuple -> list of fragment indices it generates (for exact top-200 slot oracle)
    bp_to_frags: dict[tuple[int, ...], list[int]] | None = None
    if compute_ceilings:
        bp_to_frags = {}
        for fi in range(len(k_arr)):
            kk = int(k_arr[fi])
            key = () if kk == 0 else tuple(int(bp[fi, j]) for j in range(kk))
            bp_to_frags.setdefault(key, []).append(fi)

    out_rows = []
    t_match_tot = 0.0
    for item in spec_items:
        row_idx, pmz, rmz, rit, stratum = item
        tm0 = time.perf_counter()
        tv = C.term_peaks(rmz, rit, pmz, "[M+H]+")
        fv = C.full_cleaned_peaks(rmz, rit, pmz)
        # Match full cleaned peaks (the Stage 1/2 training target: <= precursor + 0.05 Da, top 100)
        if fv is None:
            continue
        f_cut, f_mz, f_w, f_it = fv
        b_idx, b_kind, b_err = match_peaks_to_fragments(
            f_mz, mass, frag_h, frag_o, k_arr, bond_pen, total_hs, allow_water, tol_da, tol_ppm
        )
        # Collect unique breakpoint sets ordered by explained intensity (strongest first), always starting with root ()
        bp_inten: dict[tuple[int, ...], float] = {(): 0.0}
        matched_it = 0.0
        n_matched_peaks = 0
        n_water_peaks = 0
        for pi in range(len(f_mz)):
            fi = int(b_idx[pi])
            if fi >= 0:
                n_matched_peaks += 1
                matched_it += float(f_it[pi])
                if int(b_kind[pi]) >= 2:
                    n_water_peaks += 1
                kk = int(k_arr[fi])
                key = () if kk == 0 else tuple(int(bp[fi, j]) for j in range(kk))
                bp_inten[key] = bp_inten.get(key, 0.0) + float(f_it[pi])

        # Sort non-root breakpoint sets by explained intensity descending, cap at max_bp
        non_root = [(k, v) for k, v in bp_inten.items() if len(k) > 0]
        non_root.sort(key=lambda kv: (-kv[1], len(kv[0]), kv[0]))
        selected_bps = [()] + [k for k, _ in non_root[: max_bp - 1]]
        bp_cards = [len(k) for k in selected_bps]
        # Store compact flat atom indices + quantized uint8 explained-intensity share (1..255, root always >=1)
        tot_matched = max(matched_it, 1e-12)
        bp_weights = [
            max(1, min(255, int(round(255.0 * bp_inten.get(k, 0.0) / tot_matched))))
            for k in selected_bps
        ]
        bp_atoms = [a for k in selected_bps for a in k]
        t_match_tot += time.perf_counter() - tm0

        rec = {
            "row_idx": int(row_idx),
            "stratum": stratum,
            "n_atoms": int(n),
            "n_depth3_frags": int(len(k_arr)),
            "overflow": bool(overflow),
            "n_peaks_full": int(len(f_mz)),
            "n_matched_full": int(n_matched_peaks),
            "n_water_matched_full": int(n_water_peaks),
            "n_bp_targets": int(len(selected_bps)),
            "n_bp_k1": int(sum(1 for c in bp_cards if c == 1)),
            "n_bp_k2": int(sum(1 for c in bp_cards if c == 2)),
            "n_bp_k3": int(sum(1 for c in bp_cards if c == 3)),
            "cov_full_depth3": float(matched_it / max(float(f_it.sum()), 1e-12)),
            "bp_cards": bp_cards,
            "bp_atoms": bp_atoms,
            "bp_weights": bp_weights,
        }

        if compute_ceilings and all_m_base is not None and all_m_water is not None and bp_to_frags is not None:
            # Also evaluate exact ceilings on term_peaks (and tight 4 mDa control)
            sel_fi = []
            for key in selected_bps:
                sel_fi.extend(bp_to_frags.get(key, []))
            sel_fi_arr = np.asarray(sel_fi, dtype=np.int32)
            sel_m_water = _collect_all_valid_masses(mass, frag_h, frag_o, total_hs, allow_water=True, sel_indices=sel_fi_arr)

            # Full cleaned view ceilings (10 mDa / 15 ppm and tight 4 mDa)
            rec["cov_full_d3_base_10m"] = C.coverage_forward(f_mz, f_it, all_m_base[all_m_base <= f_cut])
            rec["cov_full_d3_water_10m"] = C.coverage_forward(f_mz, f_it, all_m_water[all_m_water <= f_cut])
            rec["cov_full_d3_water_4m"] = C.coverage_forward(f_mz, f_it, all_m_water[all_m_water <= f_cut], tol_da=0.004, tol_ppm=0.0)
            rec["cov_full_sel200_water_10m"] = C.coverage_forward(f_mz, f_it, sel_m_water[sel_m_water <= f_cut])
            om_w, oi_w = C.oracle_intensity_spectrum(f_mz, f_it, all_m_water, f_cut)
            rec["oracle_full_d3_water"] = C.cosine_against_sim(f_cut, f_mz, f_w, om_w, oi_w)
            om_s, oi_s = C.oracle_intensity_spectrum(f_mz, f_it, sel_m_water, f_cut)
            rec["oracle_full_sel200_water"] = C.cosine_against_sim(f_cut, f_mz, f_w, om_s, oi_s)

            if tv is not None:
                t_cut, t_mz, t_w, t_it = tv
                rec["n_peaks_term"] = int(len(t_mz))
                rec["cov_term_d3_base_10m"] = C.coverage_forward(t_mz, t_it, all_m_base[all_m_base <= t_cut])
                rec["cov_term_d3_water_10m"] = C.coverage_forward(t_mz, t_it, all_m_water[all_m_water <= t_cut])
                rec["cov_term_d3_water_4m"] = C.coverage_forward(t_mz, t_it, all_m_water[all_m_water <= t_cut], tol_da=0.004, tol_ppm=0.0)
                rec["cov_term_sel200_water_10m"] = C.coverage_forward(t_mz, t_it, sel_m_water[sel_m_water <= t_cut])
                om_b, oi_b = C.oracle_intensity_spectrum(t_mz, t_it, all_m_base, t_cut)
                om_w, oi_w = C.oracle_intensity_spectrum(t_mz, t_it, all_m_water, t_cut)
                om_s, oi_s = C.oracle_intensity_spectrum(t_mz, t_it, sel_m_water, t_cut)
                rec["oracle_term_d3_base"] = C.cosine_against_sim(t_cut, t_mz, t_w, om_b, oi_b)
                rec["oracle_term_d3_water"] = C.cosine_against_sim(t_cut, t_mz, t_w, om_w, oi_w)
                rec["oracle_term_sel200_water"] = C.cosine_against_sim(t_cut, t_mz, t_w, om_s, oi_s)
            else:
                rec["n_peaks_term"] = 0
                for col in (
                    "cov_term_d3_base_10m", "cov_term_d3_water_10m", "cov_term_d3_water_4m",
                    "cov_term_sel200_water_10m", "oracle_term_d3_base", "oracle_term_d3_water", "oracle_term_sel200_water",
                ):
                    rec[col] = float("nan")

        out_rows.append(rec)

    stats = {
        "n_atoms": int(n),
        "n_frags": int(len(k_arr)),
        "n_specs": len(out_rows),
        "t_enum": t_enum,
        "t_match": t_match_tot,
        "overflow": bool(overflow),
    }
    return out_rows, stats


def _compute_frozen_glacier_ceilings(
    df_sub: pd.DataFrame,
    peaks_mz: np.ndarray,
    peaks_it: np.ndarray,
    offsets: np.ndarray,
    ckpt_path: Path,
    threads: int = 8,
) -> pd.DataFrame:
    """Compute frozen GLACIER's 200-slot valid_candidate_masses coverage & cosine ceilings on the exact same pilot rows."""
    import torch

    net = TrainableGLACIER.load(ckpt_path, threads=threads, device="cpu")
    rows = []
    # Batch by heavy atoms for speed
    df_sorted = df_sub.sort_values(["heavy_atoms", "glacier_smiles"], kind="mergesort")
    bs = 16
    indices = df_sorted.index.to_numpy()
    orig_row_idx = df_sorted["row_idx"].to_numpy()
    sm_arr = df_sorted["glacier_smiles"].to_numpy()
    en_arr = df_sorted["energy"].to_numpy(dtype=np.float64)
    in_arr = df_sorted["instrument_class"].astype(str).to_numpy()
    pmz_arr = df_sorted["precursor_mz"].to_numpy(dtype=np.float64)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for start in range(0, len(indices), bs):
            end = min(len(indices), start + bs)
            feats = [features_of(str(sm_arr[j])) for j in range(start, end)]
            batch = prepare(
                feats,
                [float(en_arr[j]) for j in range(start, end)],
                ["[M+H]+"] * (end - start),
                [str(in_arr[j]) for j in range(start, end)],
                net.inten_instruments,
            )
            prop = net.proposals(batch)
            cand_base = net.valid_candidate_masses(batch, prop=prop, extra_losses=())
            cand_water = net.valid_candidate_masses(batch, prop=prop, extra_losses=("H2O", "2H2O"))
            counts = prop["counts"].cpu().numpy()

            for k, j in enumerate(range(start, end)):
                r = int(orig_row_idx[j])
                a, b = int(offsets[r]), int(offsets[r + 1])
                rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
                rit = np.asarray(peaks_it[a:b], dtype=np.float64)
                pmz = float(pmz_arr[j])
                cm_b = cand_base[k]
                cm_w = cand_water[k]
                fv = C.full_cleaned_peaks(rmz, rit, pmz)
                tv = C.term_peaks(rmz, rit, pmz, "[M+H]+")
                rec = {"row_idx": r, "frozen_n_frags": int(counts[k])}
                if fv is not None:
                    f_cut, f_mz, f_w, f_it = fv
                    rec["cov_full_frz_base_10m"] = C.coverage_forward(f_mz, f_it, cm_b[cm_b <= f_cut])
                    rec["cov_full_frz_water_10m"] = C.coverage_forward(f_mz, f_it, cm_w[cm_w <= f_cut])
                    rec["cov_full_frz_water_4m"] = C.coverage_forward(f_mz, f_it, cm_w[cm_w <= f_cut], tol_da=0.004, tol_ppm=0.0)
                    om_w, oi_w = C.oracle_intensity_spectrum(f_mz, f_it, cm_w, f_cut)
                    rec["oracle_full_frz_water"] = C.cosine_against_sim(f_cut, f_mz, f_w, om_w, oi_w)
                else:
                    for c in ("cov_full_frz_base_10m", "cov_full_frz_water_10m", "cov_full_frz_water_4m", "oracle_full_frz_water"):
                        rec[c] = float("nan")
                if tv is not None:
                    t_cut, t_mz, t_w, t_it = tv
                    rec["cov_term_frz_base_10m"] = C.coverage_forward(t_mz, t_it, cm_b[cm_b <= t_cut])
                    rec["cov_term_frz_water_10m"] = C.coverage_forward(t_mz, t_it, cm_w[cm_w <= t_cut])
                    rec["cov_term_frz_water_4m"] = C.coverage_forward(t_mz, t_it, cm_w[cm_w <= t_cut], tol_da=0.004, tol_ppm=0.0)
                    om_b, oi_b = C.oracle_intensity_spectrum(t_mz, t_it, cm_b, t_cut)
                    om_w, oi_w = C.oracle_intensity_spectrum(t_mz, t_it, cm_w, t_cut)
                    rec["oracle_term_frz_base"] = C.cosine_against_sim(t_cut, t_mz, t_w, om_b, oi_b)
                    rec["oracle_term_frz_water"] = C.cosine_against_sim(t_cut, t_mz, t_w, om_w, oi_w)
                else:
                    for c in (
                        "cov_term_frz_base_10m", "cov_term_frz_water_10m", "cov_term_frz_water_4m",
                        "oracle_term_frz_base", "oracle_term_frz_water",
                    ):
                        rec[c] = float("nan")
                rows.append(rec)
    return pd.DataFrame(rows)


def _warmup_numba() -> None:
    """Compile Numba kernels once before forking workers."""
    n, adj_lo, adj_hi, am, ah, ao, bc, ths = _mol_graph_arrays("CCO")
    bp, ka, m, fh, fo, _, bpen, _, _, _ = enumerate_depth3_fragments(n, adj_lo, adj_hi, am, ah, ao, bc)
    match_peaks_to_fragments(np.array([47.049], dtype=np.float64), m, fh, fo, ka, bpen, ths, True, 0.01, 15.0)


def run_pilot(args) -> None:
    """Mandatory 1,000-spectrum Stage 2 pilot (simulator-timstof.md §9): timing, disk, timsTOF check & ceiling headroom."""
    table_dir = Path(args.table)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with lock(out_dir):
        df = pd.read_parquet(table_dir / "spectra.parquet")
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        # Sample 1,000 stratified spectra strictly from split in {train, val} (prefer val, top up from train):
        #   250 cho_only (nat <= 30), 250 cho_only (nat > 30), 300 enveda-180 timsTOF, 200 other_non_cho
        rng = np.random.default_rng(args.seed)
        valid = (df["n_peaks_frag"] > 0).to_numpy() & df["split"].isin(["train", "val"]).to_numpy()

        strata_defs = [
            ("cho_small", valid & df["cho_only"].to_numpy() & (df["heavy_atoms"].to_numpy() <= 30), 250),
            ("cho_large", valid & df["cho_only"].to_numpy() & (df["heavy_atoms"].to_numpy() > 30), 250),
            ("enveda180_timstof", valid & (df["ingest_lib"] == "enveda-180").to_numpy(), 300),
            ("other_public", valid & (~df["cho_only"].to_numpy()) & (df["ingest_lib"] != "enveda-180").to_numpy(), 200),
        ]
        picks = []
        stratum_map: dict[int, str] = {}
        for name, mask, n_want in strata_defs:
            # Prefer val rows first (unseen by Stage 1 training), top up from train if fewer than n_want
            val_cands = np.flatnonzero(mask & (df["split"] == "val").to_numpy())
            tr_cands = np.flatnonzero(mask & (df["split"] == "train").to_numpy())
            if len(val_cands) >= n_want:
                sel = rng.choice(val_cands, size=n_want, replace=False)
            else:
                need = min(n_want - len(val_cands), len(tr_cands))
                sel = np.concatenate([val_cands, rng.choice(tr_cands, size=need, replace=False)])
            for r in sel:
                picks.append(int(r))
                stratum_map[int(r)] = name

        picks = sorted(picks)
        sub = df.iloc[picks].copy()
        sub["row_idx"] = picks
        sub["stratum"] = [stratum_map[r] for r in picks]

        C.log(f"Stage 2 pilot: {len(sub):,} spectra across {sub['glacier_smiles'].nunique():,} unique molecules")
        _warmup_numba()

        # Group tasks by unique SMILES
        mol_groups: dict[str, list] = {}
        for _, r in sub.iterrows():
            ri = int(r["row_idx"])
            a, b = int(offsets[ri]), int(offsets[ri + 1])
            rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
            rit = np.asarray(peaks_it[a:b], dtype=np.float64)
            mol_groups.setdefault(str(r["glacier_smiles"]), []).append(
                (ri, float(r["precursor_mz"]), rmz, rit, str(r["stratum"]))
            )

        tasks = [
            (smi, items, True, C.TOL_DA, C.TOL_PPM, args.max_bp, True)
            for smi, items in mol_groups.items()
        ]
        n_workers = max(1, min(args.workers, os.cpu_count() or 1))
        C.log(f"Running exact depth-<=3 MAGMa breakpoint enumeration + matching on {n_workers} CPU workers...")
        t0 = time.perf_counter()
        all_rows = []
        mol_stats = []
        if n_workers == 1:
            for t in tasks:
                rr, st = _label_molecule_group(t)
                all_rows.extend(rr)
                mol_stats.append(st)
        else:
            with get_context("fork").Pool(n_workers) as pool:
                for rr, st in pool.imap_unordered(_label_molecule_group, tasks, chunksize=4):
                    all_rows.extend(rr)
                    mol_stats.append(st)
        wall_label = time.perf_counter() - t0
        C.log(f"Labelling done in {wall_label:.2f} s ({wall_label * 1000 / max(len(all_rows), 1):.2f} ms/spectrum wall across {n_workers} workers)")

        lab_df = pd.DataFrame(all_rows).sort_values("row_idx").reset_index(drop=True)
        # Measure exact serialized disk footprint of the compact label columns ONLY
        compact_cols = ["row_idx", "n_atoms", "n_bp_targets", "bp_cards", "bp_atoms"]
        pq.write_table(
            pa.Table.from_pandas(lab_df[compact_cols], preserve_index=False),
            out_dir / "pilot_labels_compact.parquet",
            compression="zstd",
        )
        disk_bytes = (out_dir / "pilot_labels_compact.parquet").stat().st_size

        # Compute frozen GLACIER 200-slot ceilings on the exact same 1,000 spectra!
        C.log(f"Computing frozen GLACIER 200-slot ceilings on the same {len(sub):,} spectra...")
        t_frz = time.perf_counter()
        frz_df = _compute_frozen_glacier_ceilings(sub, peaks_mz, peaks_it, offsets, Path(args.ckpt), threads=n_workers)
        C.log(f"Frozen GLACIER ceilings done in {time.perf_counter() - t_frz:.1f} s")

        merged_df = lab_df.merge(frz_df, on="row_idx", how="inner")
        pq.write_table(
            pa.Table.from_pandas(merged_df.drop(columns=["bp_cards", "bp_atoms"]), preserve_index=False),
            out_dir / "pilot_metrics.parquet",
            compression="zstd",
        )

        st_df = pd.DataFrame(mol_stats)
        summary = {
            "n_spectra": int(len(merged_df)),
            "n_molecules": int(len(st_df)),
            "workers": int(n_workers),
            "wall_seconds": round(wall_label, 3),
            "ms_per_spectrum_wall": round(wall_label * 1000.0 / max(len(merged_df), 1), 3),
            "ms_per_mol_cpu_mean": round(float(st_df["t_enum"].mean() * 1000.0), 3),
            "ms_per_mol_cpu_p90": round(float(st_df["t_enum"].quantile(0.90) * 1000.0), 3),
            "ms_per_mol_cpu_max": round(float(st_df["t_enum"].max() * 1000.0), 3),
            "ms_per_spec_match_cpu_mean": round(float(st_df["t_match"].sum() * 1000.0 / max(len(merged_df), 1)), 3),
            "overflow_mols": int(st_df["overflow"].sum()),
            "disk_bytes_1000": int(disk_bytes),
            "bytes_per_spectrum_compressed": round(disk_bytes / max(len(merged_df), 1), 1),
            "est_disk_mb_100k_spectra": round(disk_bytes * 100.0 / (1024 * 1024), 2),
            "by_stratum": {},
        }

        print("\n=== STAGE 2 MANDATORY 1,000-SPECTRUM PILOT RESULTS ===", flush=True)
        print(
            f"Timing ({n_workers} cores): {wall_label:.2f}s wall ({summary['ms_per_spectrum_wall']:.2f} ms/spec) | "
            f"enum/mol CPU: mean={summary['ms_per_mol_cpu_mean']:.1f}ms, p90={summary['ms_per_mol_cpu_p90']:.1f}ms, max={summary['ms_per_mol_cpu_max']:.1f}ms | "
            f"overflow={summary['overflow_mols']}",
            flush=True,
        )
        print(
            f"Disk: {disk_bytes:,} bytes for {len(merged_df)} spectra ({summary['bytes_per_spectrum_compressed']:.1f} B/spec -> ~{summary['est_disk_mb_100k_spectra']:.1f} MB per 100k spectra)",
            flush=True,
        )
        print(
            f"{'Stratum':18s} | {'n':>4s} | {'nat':>4s} | {'pk_t':>4s} | {'bp':>4s} | "
            f"{'frz_w_cov':>9s} | {'d3_w_cov':>8s} | {'d_cov':>7s} | {'d_cov4m':>7s} | "
            f"{'frz_w_orc':>9s} | {'d3_w_orc':>8s} | {'sel200':>7s} | {'d_orc':>7s}",
            flush=True,
        )
        print("-" * 128, flush=True)

        for stratum in ("cho_small", "cho_large", "enveda180_timstof", "other_public"):
            g = merged_df[merged_df["stratum"] == stratum]
            if len(g) == 0:
                continue
            frz_cov = float(g["cov_term_frz_water_10m"].mean())
            d3_cov = float(g["cov_term_d3_water_10m"].mean())
            frz_cov4 = float(g["cov_term_frz_water_4m"].mean())
            d3_cov4 = float(g["cov_term_d3_water_4m"].mean())
            frz_orc = float(g["oracle_term_frz_water"].mean())
            d3_orc = float(g["oracle_term_d3_water"].mean())
            sel_orc = float(g["oracle_term_sel200_water"].mean())
            frz_b_orc = float(g["oracle_term_frz_base"].mean())
            d3_b_orc = float(g["oracle_term_d3_base"].mean())
            rec_s = {
                "n": int(len(g)),
                "median_atoms": float(g["n_atoms"].median()),
                "median_peaks_full": float(g["n_peaks_full"].median()),
                "median_peaks_term": float(g["n_peaks_term"].median()),
                "median_bp_targets": float(g["n_bp_targets"].median()),
                "p90_bp_targets": float(g["n_bp_targets"].quantile(0.90)),
                "mean_k1_k2_k3": [round(float(g["n_bp_k1"].mean()), 1), round(float(g["n_bp_k2"].mean()), 1), round(float(g["n_bp_k3"].mean()), 1)],
                "median_frozen_frags": float(g["frozen_n_frags"].median()),
                "median_depth3_frags": float(g["n_depth3_frags"].median()),
                "cov_term_frz_base_10m": round(float(g["cov_term_frz_base_10m"].mean()), 4),
                "cov_term_frz_water_10m": round(frz_cov, 4),
                "cov_term_d3_base_10m": round(float(g["cov_term_d3_base_10m"].mean()), 4),
                "cov_term_d3_water_10m": round(d3_cov, 4),
                "cov_term_sel200_water_10m": round(float(g["cov_term_sel200_water_10m"].mean()), 4),
                "delta_cov_term_10m": round(d3_cov - frz_cov, 4),
                "cov_term_frz_water_4m": round(frz_cov4, 4),
                "cov_term_d3_water_4m": round(d3_cov4, 4),
                "delta_cov_term_4m": round(d3_cov4 - frz_cov4, 4),
                "oracle_term_frz_base": round(frz_b_orc, 4),
                "oracle_term_d3_base": round(d3_b_orc, 4),
                "oracle_term_frz_water": round(frz_orc, 4),
                "oracle_term_d3_water": round(d3_orc, 4),
                "oracle_term_sel200_water": round(sel_orc, 4),
                "delta_oracle_term_water": round(d3_orc - frz_orc, 4),
                "delta_oracle_sel200_water": round(sel_orc - frz_orc, 4),
                "oracle_full_frz_water": round(float(g["oracle_full_frz_water"].mean()), 4),
                "oracle_full_d3_water": round(float(g["oracle_full_d3_water"].mean()), 4),
                "oracle_full_sel200_water": round(float(g["oracle_full_sel200_water"].mean()), 4),
            }
            summary["by_stratum"][stratum] = rec_s
            print(
                f"{stratum:18s} | {len(g):4d} | {rec_s['median_atoms']:4.0f} | {rec_s['median_peaks_term']:4.0f} | "
                f"{rec_s['median_bp_targets']:4.0f} | {frz_cov:9.4f} | {d3_cov:8.4f} | {d3_cov - frz_cov:+7.4f} | "
                f"{d3_cov4 - frz_cov4:+7.4f} | {frz_orc:9.4f} | {d3_orc:8.4f} | {sel_orc:7.4f} | {d3_orc - frz_orc:+7.4f}",
                flush=True,
            )

        C.write_json(summary, out_dir / "pilot_summary.json")
        C.log(f"Wrote Stage 2 pilot summary to {out_dir / 'pilot_summary.json'}")


def run_build(args) -> None:
    """Build Stage 2 breakpoint labels for a targeted subset of strictly train/val spectra."""
    table_dir = Path(args.table)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with lock(out_dir):
        df = pd.read_parquet(table_dir / "spectra.parquet")
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        rng = np.random.default_rng(args.seed)
        valid = (df["n_peaks_full"] > 0).to_numpy() & df["split"].isin(["train", "val"]).to_numpy()
        is_val = (df["split"] == "val").to_numpy()
        is_tr = (df["split"] == "train").to_numpy()
        is_cho = df["cho_only"].to_numpy()
        is_env = (df["ingest_lib"] == "enveda-180").to_numpy()
        is_np = df["ingest_lib"].isin(list({
            "enveda-np-examples", "tims_bench:plant_spikein_lib", "boku_flavonoids",
            "mona_natural_products:BEH_C18_Natural_Products_Pos", "mona_natural_products:VF-NPL-QE",
            "mona_natural_products:VF-NPL-QTOF", "massbank_2026.03", "mona", "massbank", "riken", "pluskal_ms2", "msdial",
        })).to_numpy() & (~is_env)

        # Always include:
        #   - ALL val rows (for clean validation monitoring)
        #   - ALL train cho_only spectra (56,355 spectra, 3,686 mols)
        #   - Train NP / non-enveda180 spectra (up to --max-np-train, balanced by molecule)
        #   - Stratified train enveda-180 spectra (up to --max-env-train, balanced by molecule)
        pick_mask = valid & (is_val | (is_tr & is_cho))

        # Add large non-CHO molecules (nat > 30) from train completely (critical for larger NP / peptides!)
        pick_mask |= valid & is_tr & (~is_env) & (df["heavy_atoms"].to_numpy() > 30)

        def _add_mol_balanced(cand_mask: np.ndarray, cap: int) -> None:
            cands = np.flatnonzero(cand_mask & (~pick_mask))
            if len(cands) == 0 or cap <= 0:
                return
            if len(cands) <= cap:
                pick_mask[cands] = True
                return
            # Group by molecule so we sample whole molecules cleanly (fast enumeration!)
            mkeys = df["molecule_key"].to_numpy()[cands]
            uniq_m = np.unique(mkeys)
            rng.shuffle(uniq_m)
            # Take molecules until we reach cap spectra
            mol_to_rows: dict[str, list[int]] = {}
            for r, mk in zip(cands, mkeys):
                mol_to_rows.setdefault(str(mk), []).append(int(r))
            chosen = []
            for mk in uniq_m:
                chosen.extend(mol_to_rows[str(mk)])
                if len(chosen) >= cap:
                    break
            pick_mask[np.asarray(chosen[:cap], dtype=np.int64)] = True

        _add_mol_balanced(valid & is_tr & is_np, args.max_np_train)
        _add_mol_balanced(valid & is_tr & (~is_env) & (~is_np), args.max_other_train)
        _add_mol_balanced(valid & is_tr & is_env, args.max_env_train)

        picks = np.flatnonzero(pick_mask)
        sub = df.iloc[picks].copy()
        sub["row_idx"] = picks

        C.log(
            f"Building Stage 2 labels: {len(sub):,} spectra ({sub['glacier_smiles'].nunique():,} unique mols) | "
            f"train={(sub['split'] == 'train').sum():,} (cho={((sub['split'] == 'train') & sub['cho_only']).sum():,}, "
            f"enveda180={((sub['split'] == 'train') & (sub['ingest_lib'] == 'enveda-180')).sum():,}), "
            f"val={(sub['split'] == 'val').sum():,}"
        )
        _warmup_numba()

        mol_groups: dict[str, list] = {}
        for _, r in sub.iterrows():
            ri = int(r["row_idx"])
            a, b = int(offsets[ri]), int(offsets[ri + 1])
            rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
            rit = np.asarray(peaks_it[a:b], dtype=np.float64)
            mol_groups.setdefault(str(r["glacier_smiles"]), []).append(
                (ri, float(r["precursor_mz"]), rmz, rit, str(r["split"]))
            )

        tasks = [
            (smi, items, True, C.TOL_DA, C.TOL_PPM, args.max_bp, False)
            for smi, items in mol_groups.items()
        ]
        n_workers = max(1, min(args.workers, os.cpu_count() or 1))
        t0 = time.perf_counter()
        all_rows = []
        done_mols = 0
        t_last = t0
        with get_context("fork").Pool(n_workers) as pool:
            for rr, _ in pool.imap_unordered(_label_molecule_group, tasks, chunksize=8):
                all_rows.extend(rr)
                done_mols += 1
                if time.perf_counter() - t_last >= 15.0 or done_mols == len(tasks):
                    el = time.perf_counter() - t0
                    C.log(f"  labelled {done_mols:,} / {len(tasks):,} mols ({len(all_rows):,} spectra, {done_mols / max(el, 1e-6):.1f} mols/s)")
                    t_last = time.perf_counter()

        lab_df = pd.DataFrame(all_rows).sort_values("row_idx").reset_index(drop=True)
        keep_cols = [
            "row_idx", "n_atoms", "n_peaks_full", "n_matched_full", "n_water_matched_full",
            "n_bp_targets", "n_bp_k1", "n_bp_k2", "n_bp_k3", "cov_full_depth3", "bp_cards", "bp_atoms", "bp_weights",
        ]
        out_pq = out_dir / "labels.parquet"
        pq.write_table(pa.Table.from_pandas(lab_df[keep_cols], preserve_index=False), out_pq, compression="zstd")
        rec = {
            "what": "Stage 2 exact depth-<=3 MAGMa breakpoint labels (zero gate leakage, train/val only)",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_spectra": int(len(lab_df)),
            "n_molecules": int(len(tasks)),
            "overflow_rows": int(lab_df["overflow"].sum()),
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "disk_mb": round(out_pq.stat().st_size / (1024 * 1024), 2),
            "mean_cov_full_depth3": round(float(lab_df["cov_full_depth3"].mean()), 4),
            "median_bp_targets": float(lab_df["n_bp_targets"].median()),
            "p90_bp_targets": float(lab_df["n_bp_targets"].quantile(0.90)),
            "args": vars(args),
        }
        C.write_json(rec, out_dir / "label_record.json")
        C.log(f"Saved {out_pq} ({rec['disk_mb']:.2f} MB) in {rec['wall_seconds']:.1f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["pilot", "build"], required=True)
    ap.add_argument("--table", default=str(C.TABLE_DIR))
    ap.add_argument("--ckpt", default=str(C.STAGE1_DIR / "arm3" / "best.pt"))
    ap.add_argument("--out", default=str(C.BUILD / "stage2" / "pilot"))
    ap.add_argument("--max-bp", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-np-train", type=int, default=50000)
    ap.add_argument("--max-other-train", type=int, default=30000)
    ap.add_argument("--max-env-train", type=int, default=60000)
    args = ap.parse_args()

    if args.mode == "pilot":
        run_pilot(args)
    else:
        run_build(args)


if __name__ == "__main__":
    main()
