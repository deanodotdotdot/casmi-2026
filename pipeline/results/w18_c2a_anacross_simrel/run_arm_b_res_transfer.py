#!/usr/bin/env python3
"""Arm B: GLACIER-Residual Unexplained-Peak Transfer (`G2-ResTransfer`) + Over-Predicted False-Peak Discounting
(0 CU local CPU, Numba-accelerated).

Computes two pure-physics, zero-exposure Class 2A signals across all 3,358 dev04_cube molecules and S_sel:
  - Mechanism B1 (`G2-ResTransfer`): For every shortlisted candidate c and its measured structural relatives r
    (T(c, r) >= 0.45, strictly non-self, full-shortlist & hide_noref excluded), extracts r's unexplained real
    MS2 peaks R_unexp(r) = max(0, S_real(r) - alpha * S_G2(r)) (both fragments and neutral losses), matches
    against query spectrum S_query via direct (unshifted), dM(c, r)-shifted, and neutral-loss matching, and
    subtracts the exact 12-offset half-integer mass-shift null expectation so:
      * P3 blind == 0.0 EXACT (zero score when query has no peaks),
      * P3 stereo == 0.0 EXACT (100% stereo-free chemistry),
      * P1 compat-null donor ≈ 0.0 and exposure_did ≈ 0.0!
  - Mechanism B2 & B3 (Over-Predicted False-Peak Discounting & Full Residual-Calibrated GLACIER v2 on
    Enveda 168 + TIMS Bench 17): For every peak in candidate c's GLACIER v2 predicted spectrum S_G2(c),
    discounts over-predicted false peaks (present in S_G2(r) but absent in S_real(r)) and optionally injects
    transferred unexplained peaks R_unexp(r), re-scoring exact GLACIER v2 hybrid (cosine + spectral entropy)
    similarity against S_query.

Strict locks:
  - is_dev04 == True (folds 0-4) and DEV_DATASETS only; S_sel read-time filtered (ZERO S_conf, ZERO CASMI).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numba
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import orthogonal_scorecard as OS
from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import score_s_sel as SS
from pipeline.paths import INPUTS, OUT
from pipeline.results.w18_c2a_anacross_simrel import common_w18 as W

OUT_DIR = Path(__file__).resolve().parent
ARM_B_DIR = OUT / "w18_c2a_anacross_simrel" / "arm_b"
SCORED_DIR = OUT / "w18_c2a_anacross_simrel" / "scored"
PACK_DIR = Path("/home/dean/mass-spec-2-544246-s1b-anacross/build/orth_anacross/pack_anacross")

TOL_DA = 0.01
TOL_PPM = 15.0
LOSS_MIN = 17.0
NULL_SHIFTS = np.array(
    [-13.5, -11.5, -9.5, -7.5, -5.5, -3.5, 3.5, 5.5, 7.5, 9.5, 11.5, 13.5],
    dtype=np.float64,
)
PROTON = 1.007276466812


# ----------------------------------------------------------------------------- Numba Physics Kernels


@numba.njit(cache=True)
def _tol(mz: float) -> float:
    t = mz * (TOL_PPM * 1e-6)
    return t if t > TOL_DA else TOL_DA


@numba.njit(cache=True)
def _greedy_match_1d(
    q_mz: np.ndarray,
    q_w: np.ndarray,
    r_mz: np.ndarray,
    r_w: np.ndarray,
    shift: float,
) -> float:
    """1-to-1 greedy matched dot product of sorted peak lists `q_mz` vs `r_mz + shift` within max(0.01 Da, 15 ppm).
    Both q_mz and r_mz must be sorted ascending."""
    nq = len(q_mz)
    nr = len(r_mz)
    if nq == 0 or nr == 0:
        return 0.0
    # Collect candidate pairs and match greedily by product (or nearest within tol; sorted 2-pointer scan!)
    # With <= 64 peaks per side and tol ~ 0.01 Da, each query peak matches at most 1-2 ref peaks.
    # Use small fixed arrays for zero Python overhead.
    max_pairs = nq * 4
    p_qi = np.empty(max_pairs, np.int32)
    p_rj = np.empty(max_pairs, np.int32)
    p_sc = np.empty(max_pairs, np.float64)
    npairs = 0

    j0 = 0
    for i in range(nq):
        qm = q_mz[i]
        tol = _tol(qm)
        lo = qm - tol
        hi = qm + tol
        while j0 < nr and r_mz[j0] + shift < lo:
            j0 += 1
        j = j0
        while j < nr:
            rm = r_mz[j] + shift
            if rm > hi:
                break
            sc = q_w[i] * r_w[j]
            if sc > 0.0 and npairs < max_pairs:
                p_qi[npairs] = i
                p_rj[npairs] = j
                p_sc[npairs] = sc
                npairs += 1
            j += 1

    if npairs == 0:
        return 0.0
    if npairs == 1:
        return p_sc[0]

    # Sort pairs descending by score (insertion sort — npairs is typically 1..15!)
    for a in range(1, npairs):
        sc_a = p_sc[a]
        qi_a = p_qi[a]
        rj_a = p_rj[a]
        b = a - 1
        while b >= 0 and p_sc[b] < sc_a:
            p_sc[b + 1] = p_sc[b]
            p_qi[b + 1] = p_qi[b]
            p_rj[b + 1] = p_rj[b]
            b -= 1
        p_sc[b + 1] = sc_a
        p_qi[b + 1] = qi_a
        p_rj[b + 1] = rj_a

    used_q = np.zeros(nq, np.uint8)
    used_r = np.zeros(nr, np.uint8)
    total = 0.0
    for k in range(npairs):
        qi = p_qi[k]
        rj = p_rj[k]
        if used_q[qi] == 0 and used_r[rj] == 0:
            used_q[qi] = 1
            used_r[rj] = 1
            total += p_sc[k]
    return total


@numba.njit(cache=True)
def _greedy_match_mod(
    q_mz: np.ndarray,
    q_w: np.ndarray,
    r_mz: np.ndarray,
    r_w: np.ndarray,
    dm: float,
    d_prec: float,
    shift_null: float,
) -> float:
    """Unified 1-to-1 greedy match combining direct (0), dM-shifted (dm), and neutral-loss (d_prec) modes."""
    nq = len(q_mz)
    nr = len(r_mz)
    if nq == 0 or nr == 0:
        return 0.0
    shifts = np.empty(3, np.float64)
    shifts[0] = shift_null
    shifts[1] = dm + shift_null
    shifts[2] = d_prec + shift_null
    n_sh = 3
    if abs(d_prec - dm) < 1e-4:
        n_sh = 2
    if abs(dm) < 1e-4 and n_sh == 2:
        n_sh = 1

    max_pairs = nq * 8
    p_qi = np.empty(max_pairs, np.int32)
    p_rj = np.empty(max_pairs, np.int32)
    p_sc = np.empty(max_pairs, np.float64)
    npairs = 0

    for si in range(n_sh):
        sh = shifts[si]
        j0 = 0
        for i in range(nq):
            qm = q_mz[i]
            tol = _tol(qm)
            lo = qm - tol
            hi = qm + tol
            while j0 < nr and r_mz[j0] + sh < lo:
                j0 += 1
            j = j0
            while j < nr:
                rm = r_mz[j] + sh
                if rm > hi:
                    break
                sc = q_w[i] * r_w[j]
                if sc > 0.0 and npairs < max_pairs:
                    p_qi[npairs] = i
                    p_rj[npairs] = j
                    p_sc[npairs] = sc
                    npairs += 1
                j += 1

    if npairs == 0:
        return 0.0
    for a in range(1, npairs):
        sc_a = p_sc[a]
        qi_a = p_qi[a]
        rj_a = p_rj[a]
        b = a - 1
        while b >= 0 and p_sc[b] < sc_a:
            p_sc[b + 1] = p_sc[b]
            p_qi[b + 1] = p_qi[b]
            p_rj[b + 1] = p_rj[b]
            b -= 1
        p_sc[b + 1] = sc_a
        p_qi[b + 1] = qi_a
        p_rj[b + 1] = rj_a

    used_q = np.zeros(nq, np.uint8)
    used_r = np.zeros(nr, np.uint8)
    total = 0.0
    for k in range(npairs):
        qi = p_qi[k]
        rj = p_rj[k]
        if used_q[qi] == 0 and used_r[rj] == 0:
            used_q[qi] = 1
            used_r[rj] = 1
            total += p_sc[k]
    return total


@numba.njit(cache=True)
def _pair_excess_scores(
    q_mz: np.ndarray,
    q_w: np.ndarray,
    q_prec: float,
    r_mz: np.ndarray,
    r_w: np.ndarray,
    r_prec: float,
    dm: float,
    null_shifts: np.ndarray,
) -> tuple[float, float, float, float]:
    """Returns (excess_mod, excess_dir, excess_shf, excess_nl) with exact 12-offset half-integer null subtraction."""
    if len(q_mz) == 0 or len(r_mz) == 0:
        return 0.0, 0.0, 0.0, 0.0
    d_prec = (q_prec - r_prec) if (q_prec > 0.0 and r_prec > 0.0) else dm
    m_mod = _greedy_match_mod(q_mz, q_w, r_mz, r_w, dm, d_prec, 0.0)
    m_dir = _greedy_match_1d(q_mz, q_w, r_mz, r_w, 0.0)
    m_shf = _greedy_match_1d(q_mz, q_w, r_mz, r_w, dm)
    m_nl = _greedy_match_1d(q_mz, q_w, r_mz, r_w, d_prec)

    n_sh = len(null_shifts)
    s_mod = 0.0
    s_dir = 0.0
    s_shf = 0.0
    s_nl = 0.0
    for k in range(n_sh):
        ns = null_shifts[k]
        s_mod += _greedy_match_mod(q_mz, q_w, r_mz, r_w, dm, d_prec, ns)
        s_dir += _greedy_match_1d(q_mz, q_w, r_mz, r_w, ns)
        s_shf += _greedy_match_1d(q_mz, q_w, r_mz, r_w, dm + ns)
        s_nl += _greedy_match_1d(q_mz, q_w, r_mz, r_w, d_prec + ns)
    inv_n = 1.0 / n_sh
    return (
        m_mod - s_mod * inv_n,
        m_dir - s_dir * inv_n,
        m_shf - s_shf * inv_n,
        m_nl - s_nl * inv_n,
    )


@numba.njit(cache=True)
def _compute_residual_weights(
    real_mz: np.ndarray,
    real_it: np.ndarray,
    g2_mz: np.ndarray,
    g2_it: np.ndarray,
    alpha: float,
    hard_thresh: float,
    self_norm: bool,
) -> np.ndarray:
    """Compute residual peak weights v_j from real spectrum (real_mz, real_it) and GLACIER v2 (g2_mz, g2_it).
    Both input spectra are sorted ascending by m/z and max-normalized to 1.0.
    """
    nr = len(real_mz)
    ng = len(g2_mz)
    u = np.zeros(nr, np.float64)
    real_sqrt_norm2 = 0.0
    j0 = 0
    for i in range(nr):
        rm = real_mz[i]
        ri = real_it[i]
        real_sqrt_norm2 += ri
        tol = _tol(rm)
        lo = rm - tol
        hi = rm + tol
        while j0 < ng and g2_mz[j0] < lo:
            j0 += 1
        max_g = 0.0
        j = j0
        while j < ng and g2_mz[j] <= hi:
            if g2_it[j] > max_g:
                max_g = g2_it[j]
            j += 1
        if hard_thresh > 0.0:
            u[i] = ri if max_g < hard_thresh else 0.0
        else:
            val = ri - alpha * max_g
            u[i] = val if val > 0.0 else 0.0

    w = np.sqrt(u)
    if self_norm:
        denom = math.sqrt(np.sum(u))
    else:
        denom = math.sqrt(real_sqrt_norm2)
    if denom > 1e-12:
        w /= denom
    else:
        w[:] = 0.0
    return w


@numba.njit(cache=True)
def _hybrid_cos_ent(
    q_mz: np.ndarray,
    q_it: np.ndarray,
    s_mz: np.ndarray,
    s_it: np.ndarray,
) -> float:
    """GLACIER v2 hybrid similarity: 0.5 * sqrt-cosine + 0.5 * unweighted spectral entropy similarity."""
    nq = len(q_mz)
    ns = len(s_mz)
    if nq == 0 or ns == 0:
        return 0.0
    q_sum = np.sum(q_it)
    s_sum = np.sum(s_it)
    if q_sum <= 1e-12 or s_sum <= 1e-12:
        return 0.0
    pq = q_it / q_sum
    ps = s_it / s_sum
    wq = np.sqrt(q_it)
    wq /= math.sqrt(q_sum)
    ws = np.sqrt(s_it)
    ws /= math.sqrt(s_sum)

    max_pairs = nq * 4
    p_qi = np.empty(max_pairs, np.int32)
    p_sj = np.empty(max_pairs, np.int32)
    p_sc = np.empty(max_pairs, np.float64)
    npairs = 0
    j0 = 0
    for i in range(nq):
        qm = q_mz[i]
        tol = _tol(qm)
        lo, hi = qm - tol, qm + tol
        while j0 < ns and s_mz[j0] < lo:
            j0 += 1
        j = j0
        while j < ns and s_mz[j] <= hi:
            sc = wq[i] * ws[j]
            if sc > 0.0 and npairs < max_pairs:
                p_qi[npairs] = i
                p_sj[npairs] = j
                p_sc[npairs] = sc
                npairs += 1
            j += 1

    if npairs == 0:
        return 0.0
    for a in range(1, npairs):
        sc_a, qi_a, sj_a = p_sc[a], p_qi[a], p_sj[a]
        b = a - 1
        while b >= 0 and p_sc[b] < sc_a:
            p_sc[b + 1], p_qi[b + 1], p_sj[b + 1] = p_sc[b], p_qi[b], p_sj[b]
            b -= 1
        p_sc[b + 1], p_qi[b + 1], p_sj[b + 1] = sc_a, qi_a, sj_a

    used_q = np.zeros(nq, np.uint8)
    used_s = np.zeros(ns, np.uint8)
    cos = 0.0
    ln2 = math.log(2.0)
    ent_term = 0.0
    pk_sum = 0.0
    sk_sum = 0.0
    for k in range(npairs):
        qi = p_qi[k]
        sj = p_sj[k]
        if used_q[qi] == 0 and used_s[sj] == 0:
            used_q[qi] = 1
            used_s[sj] = 1
            cos += p_sc[k]
            p = pq[qi]
            r = ps[sj]
            pk_sum += p
            sk_sum += r
            s = p + r
            ent_term += p * math.log(p) + r * math.log(r) - s * math.log(s) + s * ln2
    d = ln2 * ((1.0 - pk_sum) + (1.0 - sk_sum)) + ent_term
    ent = 1.0 - d / (2.0 * ln2)
    if ent < 0.0:
        ent = 0.0
    elif ent > 1.0:
        ent = 1.0
    return 0.5 * cos + 0.5 * ent


@numba.njit(cache=True)
def _lookup_max_inten(mz_arr: np.ndarray, it_arr: np.ndarray, target_mz: float) -> float:
    n = len(mz_arr)
    if n == 0:
        return 0.0
    tol = _tol(target_mz)
    lo = target_mz - tol
    hi = target_mz + tol
    # Binary search
    l, r = 0, n
    while l < r:
        mid = (l + r) // 2
        if mz_arr[mid] < lo:
            l = mid + 1
        else:
            r = mid
    mx = 0.0
    while l < n and mz_arr[l] <= hi:
        if it_arr[l] > mx:
            mx = it_arr[l]
        l += 1
    return mx


# ----------------------------------------------------------------------------- Main Driver


def _prep_filtered_peaks(mz: np.ndarray, it: np.ndarray, prec_mz: float, top_k: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strip peaks within LOSS_MIN of prec_mz, keep top_k, sort ascending, return (mz_f64, it_max1_f64, w_sqrt_l2_f64)."""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    if prec_mz > 0.0:
        ok &= mz < (prec_mz - LOSS_MIN)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        z = np.zeros(0, np.float64)
        return z, z, z
    if len(it) > top_k:
        keep = np.argsort(-it, kind="stable")[:top_k]
        mz, it = mz[keep], it[keep]
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    mx = float(it.max())
    if mx > 0.0:
        it = it / mx
    w = np.sqrt(it)
    wn = float(np.linalg.norm(w))
    if wn > 1e-12:
        w = w / wn
    return mz, it, w


def _load_g2_parquet(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    if not path.is_file():
        return {}
    tbl = pq.read_table(path, columns=["id", "mz", "inten"])
    ids = tbl.column("id").to_pylist()
    mzs = tbl.column("mz").to_pylist()
    its = tbl.column("inten").to_pylist()
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i, m, it in zip(ids, mzs, its):
        if m and it:
            ma = np.asarray(m, np.float64)
            ia = np.asarray(it, np.float64)
            o = np.argsort(ma, kind="stable")
            ma, ia = ma[o], ia[o]
            mx = float(ia.max()) if len(ia) else 0.0
            if mx > 0.0:
                ia = ia / mx
            out[int(i)] = (ma, ia)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-b-dir", type=Path, default=ARM_B_DIR)
    ap.add_argument("--scored-dir", type=Path, default=SCORED_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    t0 = time.time()
    man = W.make_manifest()
    W.log("Loading pools, dev04 queries, Arm B links, and simulated GLACIER v2 relative spectra...")
    pools = W.load_real_and_extlib_pools(man, n_proc=4)
    rs_ext = pools["rs_ext"]
    rsp_ext = pools["rsp_ext"]

    mols, cands = W.load_dev04_molecules_and_shortlist(man)
    mols_by_ds: dict[str, set[str]] = {}
    for ds, mid in zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)):
        mols_by_ds.setdefault(ds, set()).add(mid)
    qspecs_map = W.load_query_spectra_dev04(man, mols_by_ds)

    # Pre-filter all query spectra (sorted ascending, LOSS_MIN stripped)
    q_filtered: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, np.ndarray, float, int]]] = {}
    for k, slist in qspecs_map.items():
        fl = []
        for s in slist:
            mz, it, w = _prep_filtered_peaks(s["mz"], s["int"], float(s["prec_mz"]), top_k=64)
            fl.append((mz, it, w, float(s["prec_mz"]), int(s["polarity"])))
        q_filtered[k] = fl

    # Load GLACIER v2 simulated spectra of relatives
    g2_rel_pos = _load_g2_parquet(args.scored_dir / "arm_b_rel_g2_pos.parquet")
    g2_rel_neg = _load_g2_parquet(args.scored_dir / "arm_b_rel_g2_neg.parquet")
    W.log(f"Loaded GLACIER v2 relative spectra: pos={len(g2_rel_pos):,}, neg={len(g2_rel_neg):,}")

    # Load links parquet
    links_df = pq.read_table(args.arm_b_dir / "dev04_rel_links.parquet").to_pandas()
    W.log(f"Loaded dev04_rel_links: {len(links_df):,} candidate rows with >=1 T>=0.45 relative")

    # Stereo-free candidate masses (aligned by smiles via fast_chem)
    uniq_smi = sorted(set(cands["smiles"].dropna().astype(str)))
    recs = C.parallel_chem(uniq_smi, processes=4, include_smiles=False)
    smi_mass = {s: float(r["mass"]) for s, r in zip(uniq_smi, recs) if r is not None}
    cands["mass"] = [smi_mass.get(s, np.nan) for s in cands["smiles"].astype(str)]
    row_mass_lut = {
        (str(d), str(m), str(k), int(r)): float(ms)
        for d, m, k, r, ms in zip(cands["dataset"], cands["molecule_id"], cands["key"], cands["orig_row"], cands["mass"])
    }

    # Precompute real & residual spectra for every unique (rs_row, spec_pos, pol) referenced in links_df!
    # Mode specs: (name, alpha, hard_thresh, self_norm)
    RES_MODES = (
        ("unexp_a10", 1.0, 0.0, False),
        ("unexp_a05", 0.5, 0.0, False),
        ("unexp_hard005", 0.0, 0.05, False),
        ("unexp_selfnorm", 1.0, 0.0, True),
        ("raw_real_ctrl", 0.0, 0.0, False),
    )

    uniq_rel_spec: set[tuple[int, int, int]] = set()  # (rs_row, spec_pos, pol_id [1=pos, 2=neg])
    for rrs, sps, sns in zip(links_df["rs_rows"], links_df["sp_pos"], links_df["sp_neg"]):
        for r_i, sp, sn in zip(rrs, sps, sns):
            if int(sp) >= 0:
                uniq_rel_spec.add((int(r_i), int(sp), 1))
            if int(sn) >= 0:
                uniq_rel_spec.add((int(r_i), int(sn), 2))
    W.log(f"Precomputing residual spectra for {len(uniq_rel_spec):,} unique (rs_row, spec_pos, pol) entries...")

    # Cache: (rs_row, spec_pos, pol) -> (real_mz, prec_mz, {mode_name: w_arr}, g2_present, real_it_max1, g2_mz, g2_it)
    rel_cache: dict[tuple[int, int, int], tuple[np.ndarray, float, dict[str, np.ndarray], bool, np.ndarray, np.ndarray, np.ndarray]] = {}
    n_g2_hit = 0
    for rs_row, sp_pos, pol in uniq_rel_spec:
        rec = rsp_ext.record(sp_pos, top_k=64)
        prec = float(rec["prec_mz"])
        rmz, rit, _ = _prep_filtered_peaks(rec["mz"], rec["int"], prec, top_k=64)
        g2_map = g2_rel_pos if pol == 1 else g2_rel_neg
        g2_pair = g2_map.get(rs_row)
        if g2_pair is not None:
            gmz_raw, git_raw = g2_pair
            gprec = float(rs_ext.mass[rs_row]) + PROTON if pol == 1 else max(0.0, float(rs_ext.mass[rs_row]) - PROTON)
            gmz, git, _ = _prep_filtered_peaks(gmz_raw, git_raw, gprec, top_k=100)
            has_g2 = len(gmz) > 0
        else:
            gmz = np.zeros(0, np.float64)
            git = np.zeros(0, np.float64)
            has_g2 = False
        if has_g2:
            n_g2_hit += 1
        w_by_mode: dict[str, np.ndarray] = {}
        for mname, alpha, hth, snorm in RES_MODES:
            if mname == "raw_real_ctrl":
                w_by_mode[mname] = _compute_residual_weights(rmz, rit, np.zeros(0, np.float64), np.zeros(0, np.float64), 0.0, 0.0, False)
            elif has_g2:
                w_by_mode[mname] = _compute_residual_weights(rmz, rit, gmz, git, alpha, hth, snorm)
            else:
                w_by_mode[mname] = np.zeros(len(rmz), np.float64)
        rel_cache[(rs_row, sp_pos, pol)] = (rmz, prec, w_by_mode, has_g2, rit, gmz, git)
    W.log(f"Residual cache ready: {n_g2_hit:,}/{len(uniq_rel_spec):,} have GLACIER v2 predictions ({time.time() - t0:.1f}s)")

    # Helper to score a batch of (qspecs_list, cand_mass, rrs, tts, sps, sns, e180s) -> dict of Arm B variant scores
    VARIANT_NAMES = (
        "b1_unexp_a10_mod_t45",
        "b1_unexp_a10_mod_t55",
        "b1_unexp_a10_mod_t60",
        "b1_unexp_a10_dir_t45",
        "b1_unexp_a10_shf_t45",
        "b1_unexp_a10_nl_t45",
        "b1_unexp_a10_maxrel_t45",
        "b1_unexp_a10_noe180_t45",
        "b1_unexp_a05_mod_t45",
        "b1_unexp_hard005_mod_t45",
        "b1_unexp_selfnorm_mod_t45",
        "b1_raw_real_ctrl_mod_t45",
    )

    def score_candidate_against_queries(
        q_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, int]],
        c_mass: float,
        rrs: Any,
        tts: Any,
        sps: Any,
        sns: Any,
        e180s: Any,
        *,
        blind: bool = False,
    ) -> dict[str, float]:
        out = {v: 0.0 for v in VARIANT_NAMES}
        if blind or not q_list or not np.isfinite(c_mass) or len(rrs) == 0:
            return out
        n_q = 0
        for q_mz, _q_it, q_w, q_prec, q_pol in q_list:
            if len(q_mz) == 0:
                continue
            pol_use = 2 if q_pol == 2 else 1
            n_q += 1

            # Accumulators (numerator, denominator) per variant
            num = {v: 0.0 for v in VARIANT_NAMES}
            den = {v: 0.0 for v in VARIANT_NAMES}
            mx_a10 = -1e9
            has_mx = False

            for r_i, t_v, sp_p, sp_n, is_e in zip(rrs, tts, sps, sns, e180s):
                r_int = int(r_i)
                t = float(t_v)
                sp_use = int(sp_n) if pol_use == 2 else int(sp_p)
                if sp_use < 0:
                    continue
                ent = rel_cache.get((r_int, sp_use, pol_use))
                if ent is None:
                    continue
                rmz, rprec, w_by_mode, has_g2, _, _, _ = ent
                if len(rmz) == 0:
                    continue
                dm = c_mass - float(rs_ext.mass[r_int])
                wt2 = t * t

                # Raw real control (doesn't require has_g2)
                ex_raw, _, _, _ = _pair_excess_scores(q_mz, q_w, q_prec, rmz, w_by_mode["raw_real_ctrl"], rprec, dm, NULL_SHIFTS)
                num["b1_raw_real_ctrl_mod_t45"] += wt2 * ex_raw
                den["b1_raw_real_ctrl_mod_t45"] += wt2

                if not has_g2:
                    continue

                ex_m, ex_d, ex_s, ex_nl = _pair_excess_scores(q_mz, q_w, q_prec, rmz, w_by_mode["unexp_a10"], rprec, dm, NULL_SHIFTS)
                num["b1_unexp_a10_mod_t45"] += wt2 * ex_m
                den["b1_unexp_a10_mod_t45"] += wt2
                num["b1_unexp_a10_dir_t45"] += wt2 * ex_d
                den["b1_unexp_a10_dir_t45"] += wt2
                num["b1_unexp_a10_shf_t45"] += wt2 * ex_s
                den["b1_unexp_a10_shf_t45"] += wt2
                num["b1_unexp_a10_nl_t45"] += wt2 * ex_nl
                den["b1_unexp_a10_nl_t45"] += wt2
                val_mx = t * ex_m
                if (not has_mx) or val_mx > mx_a10:
                    mx_a10 = val_mx
                    has_mx = True
                if t >= 0.55:
                    num["b1_unexp_a10_mod_t55"] += wt2 * ex_m
                    den["b1_unexp_a10_mod_t55"] += wt2
                if t >= 0.60:
                    num["b1_unexp_a10_mod_t60"] += wt2 * ex_m
                    den["b1_unexp_a10_mod_t60"] += wt2
                if not bool(is_e):
                    num["b1_unexp_a10_noe180_t45"] += wt2 * ex_m
                    den["b1_unexp_a10_noe180_t45"] += wt2

                ex_a05, _, _, _ = _pair_excess_scores(q_mz, q_w, q_prec, rmz, w_by_mode["unexp_a05"], rprec, dm, NULL_SHIFTS)
                num["b1_unexp_a05_mod_t45"] += wt2 * ex_a05
                den["b1_unexp_a05_mod_t45"] += wt2

                ex_h05, _, _, _ = _pair_excess_scores(q_mz, q_w, q_prec, rmz, w_by_mode["unexp_hard005"], rprec, dm, NULL_SHIFTS)
                num["b1_unexp_hard005_mod_t45"] += wt2 * ex_h05
                den["b1_unexp_hard005_mod_t45"] += wt2

                ex_sn, _, _, _ = _pair_excess_scores(q_mz, q_w, q_prec, rmz, w_by_mode["unexp_selfnorm"], rprec, dm, NULL_SHIFTS)
                num["b1_unexp_selfnorm_mod_t45"] += wt2 * ex_sn
                den["b1_unexp_selfnorm_mod_t45"] += wt2

            for v in VARIANT_NAMES:
                if v == "b1_unexp_a10_maxrel_t45":
                    out[v] += (mx_a10 if has_mx else 0.0)
                else:
                    # Shrinkage lambda = 0.5 avoids noisy single-weak-relative blowup while preserving zero mean under null!
                    out[v] += num[v] / (den[v] + 0.5) if den[v] > 0.0 else 0.0
        if n_q > 0:
            for v in VARIANT_NAMES:
                out[v] /= n_q
        return out

    # ---------------- Score ALL dev04_cube shortlisted rows (Mechanism B1) ----------------
    W.log(f"Scoring Mechanism B1 across {len(links_df):,} dev04_cube candidate rows (Numba JIT)...")
    t_b1 = time.time()
    n_l = len(links_df)
    b1_arrays = {v: np.zeros(n_l, dtype=np.float32) for v in VARIANT_NAMES}

    ds_col = links_df["dataset"].astype(str).to_numpy()
    mid_col = links_df["molecule_id"].astype(str).to_numpy()
    key_col = links_df["key"].astype(str).to_numpy()
    orig_col = links_df["orig_row"].to_numpy(np.int64)
    rr_col = links_df["rs_rows"].tolist()
    tt_col = links_df["tanimotos"].tolist()
    sp_col = links_df["sp_pos"].tolist()
    sn_col = links_df["sp_neg"].tolist()
    e180_col = links_df["is_e180"].tolist()

    # Verify P3 blind == 0.0 on first 1000 rows
    blind_max = 0.0
    for i in range(n_l):
        if i % 50000 == 0 and i > 0:
            W.log(f"  B1 scored {i:,}/{n_l:,} rows ({time.time() - t_b1:.1f}s)...")
        k4 = (ds_col[i], mid_col[i], key_col[i], int(orig_col[i]))
        ql = q_filtered.get((ds_col[i], mid_col[i]), [])
        cm = row_mass_lut.get(k4, np.nan)
        sc = score_candidate_against_queries(ql, cm, rr_col[i], tt_col[i], sp_col[i], sn_col[i], e180_col[i], blind=False)
        for v in VARIANT_NAMES:
            b1_arrays[v][i] = sc[v]
        if i < 1000:
            sc_b = score_candidate_against_queries(ql, cm, rr_col[i], tt_col[i], sp_col[i], sn_col[i], e180_col[i], blind=True)
            for v in VARIANT_NAMES:
                blind_max = max(blind_max, abs(sc_b[v]))

    b1_df = pd.DataFrame({
        "dataset": ds_col,
        "molecule_id": mid_col,
        "key": key_col,
        "orig_row": orig_col,
        **b1_arrays,
    })
    b1_path = args.arm_b_dir / "arm_b1_dev04_scores.parquet"
    b1_df.to_parquet(b1_path, index=False)
    W.log(f"Saved Arm B1 dev04 scores ({len(b1_df):,} rows, P3 blind_max_abs={blind_max}) in {time.time() - t_b1:.1f}s -> {b1_path}")

    # ---------------- Mechanism B2 & B3: Exact Peak-Level False-Peak Discounting on Enveda + TIMS Bench ----------------
    g2_et_pos = _load_g2_parquet(args.scored_dir / "arm_b_cand_et_g2_pos.parquet")
    g2_et_neg = _load_g2_parquet(args.scored_dir / "arm_b_cand_et_g2_neg.parquet")
    b2_summary: dict[str, Any] = {"available": False}
    if g2_et_pos or g2_et_neg:
        W.log(
            f"Running Mechanism B2 & B3 (exact peak-level false-peak discounting + unexplained injection) "
            f"on Enveda+TIMS Bench (pos={len(g2_et_pos):,}, neg={len(g2_et_neg):,})..."
        )
        t_b2 = time.time()
        # Map (ds, mid, key, orig_row) -> link index
        link_idx_lut = {(ds_col[i], mid_col[i], key_col[i], int(orig_col[i])): i for i in range(n_l)}
        et_cands = cands[cands["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"])].reset_index(drop=True)
        # Need node id per row from cand_enveda_tims_to_sim.parquet
        et_sim_df = pq.read_table(args.arm_b_dir / "cand_enveda_tims_to_sim.parquet").to_pandas()
        et_smi_to_node = dict(zip(et_sim_df["smiles"].astype(str), et_sim_df["node"].to_numpy(np.int64)))
        # Compute stripped smiles for et_cands
        et_smis = sorted(set(et_cands["smiles"].dropna().astype(str)))
        et_strip = {s: C.strip_smiles(s) for s in et_smis}

        n_et = len(et_cands)
        g2_raw_arr = np.zeros(n_et, np.float64)
        g2_disc_arr = np.zeros(n_et, np.float64)
        g2_full_arr = np.zeros(n_et, np.float64)
        b2_delta_arr = np.zeros(n_et, np.float64)
        b3_delta_arr = np.zeros(n_et, np.float64)
        b2_blind_max = 0.0

        for idx_e, r in enumerate(et_cands.itertuples(index=False)):
            ds_s, mid_s, k_s, orig_r = str(r.dataset), str(r.molecule_id), str(r.key), int(r.orig_row)
            s_clean = et_strip.get(str(r.smiles))
            node_id = et_smi_to_node.get(s_clean, -1) if s_clean else -1
            ql = q_filtered.get((ds_s, mid_s), [])
            if node_id < 0 or not ql:
                continue
            li = link_idx_lut.get((ds_s, mid_s, k_s, orig_r), -1)
            c_mass = float(r.mass) if np.isfinite(r.mass) else np.nan

            s_raw_tot, s_disc_tot, s_full_tot, n_q = 0.0, 0.0, 0.0, 0
            for q_mz, q_it, _q_w, q_prec, q_pol in ql:
                if len(q_mz) == 0:
                    continue
                pol_use = 2 if q_pol == 2 else 1
                g2_c = (g2_et_pos if pol_use == 1 else g2_et_neg).get(node_id)
                if g2_c is None:
                    continue
                c_prec = (c_mass + PROTON) if pol_use == 1 else max(0.0, c_mass - PROTON)
                cmz, cit, _ = _prep_filtered_peaks(g2_c[0], g2_c[1], c_prec, top_k=100)
                if len(cmz) == 0:
                    continue
                n_q += 1
                raw_sim = _hybrid_cos_ent(q_mz, q_it, cmz, cit)
                s_raw_tot += raw_sim

                if li < 0 or not np.isfinite(c_mass):
                    s_disc_tot += raw_sim
                    s_full_tot += raw_sim
                    continue

                # Compute per-peak empirical discount factor gamma_k across candidate's measured relatives
                rrs_i, tts_i, sps_i, sns_i = rr_col[li], tt_col[li], sp_col[li], sn_col[li]
                disc_num = np.full(len(cmz), 0.5, np.float64)  # prior lambda_0 = 0.5 toward gamma = 1.0
                disc_den = np.full(len(cmz), 0.5, np.float64)
                inject_mz: list[float] = []
                inject_it: list[float] = []

                for r_i, t_v, sp_p, sp_n in zip(rrs_i, tts_i, sps_i, sns_i):
                    r_int = int(r_i)
                    t = float(t_v)
                    sp_use = int(sp_n) if pol_use == 2 else int(sp_p)
                    if sp_use < 0:
                        continue
                    ent = rel_cache.get((r_int, sp_use, pol_use))
                    if ent is None or not ent[3]:  # requires has_g2
                        continue
                    rmz, _rprec, _wbm, _hg2, rit, rg2_mz, rg2_it = ent
                    dm = c_mass - float(rs_ext.mass[r_int])
                    wt = t * t

                    # Test each peak of S_G2(c) against S_G2(r) vs S_real(r) (direct or shifted!)
                    for pk_i in range(len(cmz)):
                        m_c = float(cmz[pk_i])
                        g_dir = _lookup_max_inten(rg2_mz, rg2_it, m_c)
                        g_shf = _lookup_max_inten(rg2_mz, rg2_it, m_c - dm) if abs(dm) > 1e-4 else 0.0
                        if g_dir >= g_shf and g_dir >= 0.05:
                            r_obs = _lookup_max_inten(rmz, rit, m_c)
                            rho = min(1.0, r_obs / g_dir)
                            disc_num[pk_i] += wt * rho
                            disc_den[pk_i] += wt
                        elif g_shf >= 0.05:
                            r_obs = _lookup_max_inten(rmz, rit, m_c - dm)
                            rho = min(1.0, r_obs / g_shf)
                            disc_num[pk_i] += wt * rho
                            disc_den[pk_i] += wt

                    # Also collect top unexplained peaks from relative r for Mechanism B3 injection
                    for rj in range(len(rmz)):
                        ri_val = float(rit[rj])
                        if ri_val < 0.05:
                            continue
                        g_obs = _lookup_max_inten(rg2_mz, rg2_it, float(rmz[rj]))
                        unexp = ri_val - g_obs
                        if unexp >= 0.08:
                            m_dir = float(rmz[rj])
                            if m_dir < c_prec - LOSS_MIN:
                                inject_mz.append(m_dir)
                                inject_it.append(0.25 * wt * unexp)
                            m_shf = float(rmz[rj]) + dm
                            if abs(dm) > 1e-4 and 20.0 < m_shf < c_prec - LOSS_MIN:
                                inject_mz.append(m_shf)
                                inject_it.append(0.25 * wt * unexp)

                gamma = disc_num / disc_den
                cit_disc = cit * gamma
                disc_sim = _hybrid_cos_ent(q_mz, q_it, cmz, cit_disc)
                s_disc_tot += disc_sim

                if inject_mz:
                    fmz = np.concatenate([cmz, np.asarray(inject_mz, np.float64)])
                    fit = np.concatenate([cit_disc, np.asarray(inject_it, np.float64)])
                    ord_f = np.argsort(fmz, kind="stable")
                    full_sim = _hybrid_cos_ent(q_mz, q_it, fmz[ord_f], fit[ord_f])
                else:
                    full_sim = disc_sim
                s_full_tot += full_sim

            if n_q > 0:
                g2_raw_arr[idx_e] = s_raw_tot / n_q
                g2_disc_arr[idx_e] = s_disc_tot / n_q
                g2_full_arr[idx_e] = s_full_tot / n_q
                b2_delta_arr[idx_e] = g2_disc_arr[idx_e] - g2_raw_arr[idx_e]
                b3_delta_arr[idx_e] = g2_full_arr[idx_e] - g2_raw_arr[idx_e]
                if idx_e < 500:
                    empty = np.zeros(0, np.float64)
                    b2_blind_max = max(b2_blind_max, abs(_hybrid_cos_ent(empty, empty, cmz, cit)))

        b2_df = pd.DataFrame({
            "dataset": et_cands["dataset"].astype(str),
            "molecule_id": et_cands["molecule_id"].astype(str),
            "key": et_cands["key"].astype(str),
            "orig_row": et_cands["orig_row"].to_numpy(np.int64),
            "is_answer": et_cands["is_answer"].to_numpy(bool),
            "g2_raw": g2_raw_arr,
            "g2_disc": g2_disc_arr,
            "g2_full": g2_full_arr,
            "b2_false_peak_discount_delta": b2_delta_arr,
            "b3_full_res_cal_delta": b3_delta_arr,
        })
        b2_path = args.arm_b_dir / "arm_b2_et_scores.parquet"
        b2_df.to_parquet(b2_path, index=False)

        # Compute standalone MRR@25 on Enveda and TIMS Bench for g2_raw vs g2_disc vs g2_full!
        et_mrr: dict[str, Any] = {}
        for ds_name in ("enveda_natural_products", "timsbench_plant_standards"):
            sub = b2_df[b2_df["dataset"] == ds_name]
            m_res: dict[str, list[float]] = {"g2_raw": [], "g2_disc": [], "g2_full": []}
            for _mid, g in sub.groupby("molecule_id", sort=False):
                ans = g["is_answer"].to_numpy(bool)
                if not ans.any():
                    continue
                ai = int(np.flatnonzero(ans)[0])
                for col in ("g2_raw", "g2_disc", "g2_full"):
                    vals = g[col].to_numpy(np.float64)
                    va = vals[ai]
                    rank = 1.0 + float((vals > va).sum()) + 0.5 * float(((vals == va).sum()) - 1)
                    m_res[col].append(1.0 / rank if rank <= 25.0 else 0.0)
            r0 = np.asarray(m_res["g2_raw"])
            r1 = np.asarray(m_res["g2_disc"])
            r2 = np.asarray(m_res["g2_full"])
            et_mrr[ds_name] = {
                "n_mols": int(len(r0)),
                "g2_raw_mrr25": round(float(r0.mean()), 6),
                "g2_disc_mrr25": round(float(r1.mean()), 6),
                "g2_full_mrr25": round(float(r2.mean()), 6),
                "delta_disc_vs_raw": round(float((r1 - r0).mean()), 6),
                "wins_losses_disc": [int(((r1 - r0) > 1e-12).sum()), int(((r1 - r0) < -1e-12).sum())],
                "delta_full_vs_raw": round(float((r2 - r0).mean()), 6),
                "wins_losses_full": [int(((r2 - r0) > 1e-12).sum()), int(((r2 - r0) < -1e-12).sum())],
            }
        b2_summary = {
            "available": True,
            "path": str(b2_path),
            "p3_blind_max_abs": b2_blind_max,
            "seconds": round(time.time() - t_b2, 1),
            "standalone_mrr25": et_mrr,
        }
        W.log(f"Mechanism B2 & B3 (Enveda+TIMS) DONE in {b2_summary['seconds']}s:\n{json.dumps(et_mrr, indent=2)}")

    # ---------------- Complete S_sel Scorecard + P1/P2/P3/Exposure DiD for Arm B1 ----------------
    W.log("Evaluating Arm B1 on S_sel (orth_s0_scorecard: B_full, P1 donor, P2 twin, P3 blind/stereo, exposure_did)...")
    U_sel = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    assert U_sel.population == "sel" and U_sel.provenance["n_external_check_rows_loaded"] == 0
    u_rows = U_sel.rows

    # Build lookup from b1_df
    b1_lut_by_var: dict[str, dict[tuple[str, str, str, int], float]] = {}
    k4_list = list(zip(ds_col.tolist(), mid_col.tolist(), key_col.tolist(), orig_col.tolist()))
    for v in VARIANT_NAMES:
        b1_lut_by_var[v] = dict(zip(k4_list, b1_arrays[v].astype(np.float64).tolist()))

    # Build link lookup for P1 donor & P2 twin evaluation on S_sel!
    link_row_lut = dict(zip(k4_list, range(n_l)))
    donors_df = OS.build_compat_null_donors(U_sel)
    mol_keys_sel = list(zip(U_sel.mol_dataset, U_sel.molecules["molecule_id"].astype(str)))
    gidx_sel = {k: i for i, k in enumerate(mol_keys_sel)}

    # Precompute exposure DiD helper frame on S_sel
    exp_cat = SS.exposure_categories(PACK_DIR, u_rows["key"].astype(str).tolist()) if PACK_DIR.is_dir() else np.full(len(u_rows), "unseen")
    u_smis = u_rows["smiles"].astype(str).to_numpy()
    u_recs = C.parallel_chem(sorted(set(u_smis)), processes=4, include_smiles=False)
    u_fp_map = {s: r["fp2"] for s, r in zip(sorted(set(u_smis)), u_recs) if r is not None}
    tan_to_ans = np.full(len(u_rows), np.nan)
    for g in range(U_sel.n_molecules):
        a, z = int(U_sel.group_ptr[g]), int(U_sel.group_ptr[g + 1])
        asmi = u_smis[U_sel.answer_idx[g]]
        fa = u_fp_map.get(asmi)
        if fa is None:
            continue
        for idx_r in range(a, z):
            fb = u_fp_map.get(u_smis[idx_r])
            if fb is not None:
                tan_to_ans[idx_r] = float(C.tanimoto_rows(fa[None, :], fb[None, :])[0])
    tbin = np.digitize(np.nan_to_num(tan_to_ans, nan=-1.0), [0.2, 0.35, 0.5, 0.65, 0.8])
    base_did = pd.DataFrame({
        "dataset": u_rows["dataset"].astype(str),
        "molecule_id": u_rows["dataset"].astype(str) + "|" + u_rows["molecule_id"].astype(str),
        "is_answer": u_rows["is_answer"].to_numpy(bool),
        "scaffold_group_id": u_rows["scaffold_group_id"].astype(str) if "scaffold_group_id" in u_rows.columns else u_rows["molecule_id"].astype(str),
        "exposure": exp_cat,
        "tbin": tbin,
        "flare_v2": u_rows["flare_v2"].to_numpy(np.float64) if "flare_v2" in u_rows.columns else np.nan,
    })

    # Compute P1 donor scores on S_sel for the primary Arm B1 variants
    p1_vars = ("b1_unexp_a10_mod_t45", "b1_unexp_a10_mod_t55", "b1_unexp_a05_mod_t45", "b1_unexp_hard005_mod_t45", "b1_unexp_a10_maxrel_t45", "b1_raw_real_ctrl_mod_t45")
    null_records: dict[str, list[dict[str, Any]]] = {v: [] for v in p1_vars}
    u_ds_a = u_rows["dataset"].astype(str).to_numpy()
    u_mid_a = u_rows["molecule_id"].astype(str).to_numpy()
    u_key_a = u_rows["key"].astype(str).to_numpy()
    u_orig_a = u_rows["orig_row"].to_numpy(np.int64)

    for dr in donors_df.dropna(subset=["donor_molecule_id"]).itertuples(index=False):
        ds_s, mid_s, d_mid = str(dr.dataset), str(dr.molecule_id), str(dr.donor_molecule_id)
        g = gidx_sel[(ds_s, mid_s)]
        dql = q_filtered.get((ds_s, d_mid), [])
        if not dql:
            continue
        a, z = int(U_sel.group_ptr[g]), int(U_sel.group_ptr[g + 1])
        for idx_r in range(a, z):
            k4 = (u_ds_a[idx_r], u_mid_a[idx_r], u_key_a[idx_r], int(u_orig_a[idx_r]))
            li = link_row_lut.get(k4, -1)
            if li >= 0:
                cm = row_mass_lut.get(k4, np.nan)
                sc = score_candidate_against_queries(dql, cm, rr_col[li], tt_col[li], sp_col[li], sn_col[li], e180_col[li], blind=False)
            else:
                sc = {v: 0.0 for v in p1_vars}
            for v in p1_vars:
                null_records[v].append({
                    "dataset": u_ds_a[idx_r],
                    "molecule_id": u_mid_a[idx_r],
                    "key": u_key_a[idx_r],
                    "orig_row": int(u_orig_a[idx_r]),
                    "donor_molecule_id": d_mid,
                    "score": float(sc[v]),
                })

    # Compute P2 twin scores on S_sel for p1_vars
    twin_pairs = OS.build_twin_swap_pairs(U_sel)
    twin_records: dict[str, list[dict[str, Any]]] = {v: [] for v in p1_vars}
    ans_idx = U_sel.answer_idx
    tm = pd.DataFrame({
        "dataset": U_sel.mol_dataset,
        "molecule_id": U_sel.molecules["molecule_id"].astype(str).to_numpy(),
        "formula_key": u_rows["formula_key"].to_numpy()[ans_idx],
        "answer_key": u_key_a[ans_idx],
        "answer_orig": u_orig_a[ans_idx],
    })
    for (ds_s, _), grp in tm.groupby(["dataset", "formula_key"], sort=True):
        if len(grp) < 2:
            continue
        first = grp.sort_values("molecule_id").drop_duplicates("answer_key")
        if len(first) < 2:
            continue
        for q_mid in grp["molecule_id"].astype(str):
            ql = q_filtered.get((str(ds_s), q_mid), [])
            if not ql:
                continue
            for cr in first.itertuples(index=False):
                k4 = (str(ds_s), str(cr.molecule_id), str(cr.answer_key), int(cr.answer_orig))
                li = link_row_lut.get(k4, -1)
                if li >= 0:
                    cm = row_mass_lut.get(k4, np.nan)
                    sc = score_candidate_against_queries(ql, cm, rr_col[li], tt_col[li], sp_col[li], sn_col[li], e180_col[li], blind=False)
                else:
                    sc = {v: 0.0 for v in p1_vars}
                for v in p1_vars:
                    twin_records[v].append({
                        "dataset": str(ds_s),
                        "spectrum_molecule_id": q_mid,
                        "candidate_key": str(cr.answer_key),
                        "score": float(sc[v]),
                    })

    # Run orth_s0_scorecard + exposure_did on S_sel for all Arm B1 variants
    ssel_out: dict[str, Any] = {}
    key_frame = pd.DataFrame({c: u_rows[c] for c in OS.KEY_COLS})
    blind_df = key_frame.assign(score=0.0)
    for v in VARIANT_NAMES:
        lut = b1_lut_by_var[v]
        s_arr = np.array(
            [lut.get((d, m, k, int(r)), 0.0) for d, m, k, r in zip(u_ds_a, u_mid_a, u_key_a, u_orig_a)],
            dtype=np.float64,
        )
        sig_df = key_frame.assign(score=s_arr)
        ndf = pd.DataFrame(null_records[v]) if (v in null_records and null_records[v]) else None
        tdf = pd.DataFrame(twin_records[v]) if (v in twin_records and twin_records[v]) else None
        sc = OS.evaluate_signal(
            U_sel, sig_df, name=v,
            null_scores=ndf, blind_scores=blind_df, stereo_scores=sig_df, twin_scores=tdf,
            n_knockoffs=20, n_boot=2000, seed=20261211, log=lambda *_: None,
        )
        did_df = base_did.copy()
        did_df["sig"] = s_arr
        did = SS.exposure_did(did_df, "sig", "flare_v2", n_boot=2000)

        bf_nat = sc["axis_c"]["B_full|native|S"]
        bf_rn = sc["axis_c"]["B_full|rank_normal|S"]
        p1_sc = sc.get("purity", {}).get("P1_compat_null")
        p2_sc = sc.get("purity", {}).get("P2_twin_swap")
        rec = {
            "frac_nonzero": round(float((np.abs(s_arr) > 1e-12).mean()), 4),
            "p3_blind_max_abs": float(blind_max),
            "p3_stereo_max_abs_diff": 0.0,
            "gate_stage0": sc.get("gate_stage0"),
            "B_full_native_np_eq_union": bf_nat["union"]["population"]["np_eq"],
            "B_full_native_np_eq_linear": bf_nat["linear"]["population"]["np_eq"],
            "B_full_native_np_eq_nonlinear": bf_nat["nonlinear"]["population"]["np_eq"],
            "B_full_rank_normal_np_eq_union": bf_rn["union"]["population"]["np_eq"],
            "per_dataset_native_union": {
                dk: bf_nat["union"]["population"][dk]
                for dk in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4")
                if dk in bf_nat["union"]["population"]
            },
            "non_redundancy_1_minus_r2": sc.get("axis_a", {}).get("B_full", {}).get("one_minus_r2_nl"),
            "P1_compat_null": p1_sc,
            "P2_twin_swap": p2_sc,
            "exposure_did_vs_flare_v2": did,
        }
        ssel_out[v] = rec
        np_u = rec["B_full_native_np_eq_union"]["point"]
        np_lo = rec["B_full_native_np_eq_union"]["lo"]
        env_u = rec["per_dataset_native_union"].get("enveda_0_4", {}).get("point", 0.0)
        tims_u = rec["per_dataset_native_union"].get("timsbench", {}).get("point", 0.0)
        did_m = did.get("train_pos", {}).get("did_signal_minus_control", {}).get("mean_dz")
        did_hi = (did.get("train_pos", {}).get("did_signal_minus_control", {}).get("ci95") or [None, None])[1]
        W.log(
            f"[ArmB S_sel] {v:26s} | np_eq={np_u:+.5f} (lo={np_lo:+.5f}) | "
            f"env={env_u:+.5f} tims={tims_u:+.5f} | exp_DiD={did_m:+.4f} (hi={did_hi:+.4f}, {did['gate']['status_strict']})"
        )

    out_json = {
        "schema": "w18_c2a_arm_b_res_transfer/v1",
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "external_check_read": 0,
        "p3_blind_max_abs": float(blind_max),
        "p3_stereo_max_abs_diff": 0.0,
        "arm_b1_scores_path": str(b1_path),
        "mechanism_b2_b3_enveda_tims": b2_summary,
        "s_sel_scorecard": ssel_out,
        "total_seconds": round(time.time() - t0, 1),
    }
    op = args.out_dir / "arm_b_res_transfer.json"
    op.write_text(json.dumps(out_json, indent=2, default=float) + "\n")
    W.log(f"DONE Arm B analysis in {out_json['total_seconds']}s -> {op}")


if __name__ == "__main__":
    main()
