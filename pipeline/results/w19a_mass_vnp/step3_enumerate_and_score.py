#!/usr/bin/env python3
"""Step 3 (W19A): Exact-Mass Inverse-Delta 1-Step VNP Enumeration + Parent-Spectrum
Shifted ModCos (`ps_modcos`) + Production `ens4` (`lse_v1`) + `W13-C1 H1` Stage-1
Ranking across ALL 1,175 canonical `boardsim_ac dev_2_3` queries (0 CU, CPU only).

Single-pass multi-condition enumeration:
  - Evaluates all 3 conditions simultaneously in ONE pass per query:
      * `base`: no per-query parent deletion (Class 1 / 2A / 2B regime).
      * `3a`:   strict Leave-IK14-Out (excludes any parent whose `comp_key` OR `ik14`
                is in the query's `accepted_keys`, and excludes their library spectra
                from `ps_modcos_3a`).
      * `3b`:   strict Leave-Congener-Cluster-Out (also excludes any parent with
                Morgan-2048 r=2 Tanimoto >= 0.72 to the query's true structure, and
                excludes all such `T >= 0.72` library spectra from `ps_modcos_3b`).
  - Uses strictly blind neutral mass `M_q` and blind top-1 surviving formula for `W13-C1 H1`.
  - Evaluates exact-mass windows `[-5.0, +4.0] ppm` (`M_p in [M_q - dm_r - 5ppm, M_q - dm_r + 4ppm]`)
    AND `[-5.0, +5.0] ppm` from the same enumeration pass.
  - Fits strict 5-fold OOF (`fold` 0..4) non-negative weights (`w >= 0`) via convex
    listwise softmax cross-entropy, alongside fixed-weight and single-channel ablations.
  - Canonicalizes (`comp_key`) Top-100 Stage-1 candidates per `(query, condition)` to
    deduplicate tautomer aliases cleanly, saving Top-50 unique `comp_key`s per
    `(query, condition)` to `build/w19a_mass_vnp/top50_candidates_dev23.parquet`.

Outputs under `build/w19a_mass_vnp/`:
  - `top50_candidates_dev23.parquet`
  - `step3_results.json`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from numba import njit
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize
import torch

from pipeline import fast_chem
from pipeline.evaluation import boardsim_ac_data as BAD, judge as J
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import combiner, contrastive, scorers as rank_scorers
from pipeline.paths import INPUTS, OUT

OUT_DIR = OUT / "w19a_mass_vnp"
RANKER_DIR = INPUTS / "isomer_rank" / "ranker"

TAU_CLUSTER = float(BAD.DEFAULT_TAU_CLUSTER)  # 0.72
MODCOS_TOL_DA = 0.02
MODCOS_MIN_MATCHED = 4
MAX_PRODUCTS_PER_PARENT = 16

RXNS = list(VNG.CURATED_REACTIONS)
RXN_NAME_TO_IDX = {r.name: i for i, r in enumerate(RXNS)}
UNIQUE_DELTAS = list(VNG.UNIQUE_DELTAS)
DELTA_VECS = [np.asarray(d, dtype=np.int64) for d in UNIQUE_DELTAS]
DELTA_MASSES = np.array([float(VNG.DELTA_MASSES[d]) for d in UNIQUE_DELTAS], dtype=np.float64)
DELTA_RXN_INDICES = [
    [RXN_NAME_TO_IDX[r.name] for r in VNG.REACTIONS_BY_DELTA[d]]
    for d in UNIQUE_DELTAS
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Fast Numba Greedy Shifted ModCos on Consensus Spectra (pre-sqrt, unit L2)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _cons_shifted_modcos_one(
    am: np.ndarray,
    ai: np.ndarray,
    bm: np.ndarray,
    bi: np.ndarray,
    shift: float,
    tol: float,
    min_matched: int,
) -> float:
    """Greedy 1-to-1 shifted modified cosine between two sorted, pre-sqrt,
    unit-L2-normalized consensus spectra A (query) and B (parent), checking
    BOTH direct (`shift=0`) and shifted (`shift = prec_q - prec_p`) matches."""
    na = am.shape[0]
    nb = bm.shape[0]
    if na == 0 or nb == 0:
        return 0.0
    use_shift = abs(shift) > 1e-6
    slack = 1e-9

    # Pass 1: count candidate edges
    n = 0
    j0 = 0
    for i in range(na):
        lo = am[i] - tol - slack
        hi = am[i] + tol + slack
        while j0 < nb and bm[j0] < lo:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= hi:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - shift
            lo = target - tol - slack
            hi = target + tol + slack
            while j0 < nb and bm[j0] < lo:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= hi:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    n += 1
                j += 1
    if n < min_matched:
        return 0.0

    # Pass 2: collect edges
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        lo = am[i] - tol - slack
        hi = am[i] + tol + slack
        while j0 < nb and bm[j0] < lo:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= hi:
            if abs(am[i] - bm[j]) <= tol:
                pi[k] = i
                pj[k] = j
                w[k] = float(ai[i]) * float(bi[j])
                k += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - shift
            lo = target - tol - slack
            hi = target + tol + slack
            while j0 < nb and bm[j0] < lo:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= hi:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    pi[k] = i
                    pj[k] = j
                    w[k] = float(ai[i]) * float(bi[j])
                    k += 1
                j += 1

    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    matched = 0
    for t in range(k):
        p = order[t]
        ia = pi[p]
        jb = pj[p]
        if used_a[ia] or used_b[jb]:
            continue
        if w[p] <= 0.0:
            continue
        used_a[ia] = True
        used_b[jb] = True
        s += w[p]
        matched += 1
    if matched < min_matched:
        return 0.0
    if s > 1.0:
        s = 1.0
    return s


# ---------------------------------------------------------------------------
# Fork-shared state for Stage 3A exact-mass inverse-delta enumeration workers
# ---------------------------------------------------------------------------

_SH: dict[str, Any] = {}


def _ps_modcos_query_parent(qi: int, lib_kidx: int) -> float:
    """Max greedy shifted ModCos across all matching same-adduct consensus spectra
    of query `qi` and library parent `lib_kidx`."""
    sh = _SH
    qa, qb = int(sh["q_off"][qi]), int(sh["q_off"][qi + 1])
    if qb <= qa:
        return 0.0
    la, lb = int(sh["l_off"][lib_kidx]), int(sh["l_off"][lib_kidx + 1])
    if lb <= la:
        return 0.0

    q_add = sh["q_add"]
    q_prec = sh["q_prec"]
    q_poff = sh["q_poff"]
    q_pmz = sh["q_pmz"]
    q_pit = sh["q_pit"]

    l_add = sh["l_add"]
    l_prec = sh["l_prec"]
    l_poff = sh["l_poff"]
    l_pmz = sh["l_pmz"]
    l_pit = sh["l_pit"]

    best = 0.0
    for qe in range(qa, qb):
        aid = int(q_add[qe])
        q_p0, q_p1 = int(q_poff[qe]), int(q_poff[qe + 1])
        if q_p1 - q_p0 < MODCOS_MIN_MATCHED:
            continue
        am = q_pmz[q_p0:q_p1]
        ai = q_pit[q_p0:q_p1]
        qp = float(q_prec[qe])
        for le in range(la, lb):
            if int(l_add[le]) != aid:
                continue
            l_p0, l_p1 = int(l_poff[le]), int(l_poff[le + 1])
            if l_p1 - l_p0 < MODCOS_MIN_MATCHED:
                continue
            sc = _cons_shifted_modcos_one(
                am,
                ai,
                l_pmz[l_p0:l_p1],
                l_pit[l_p0:l_p1],
                qp - float(l_prec[le]),
                MODCOS_TOL_DA,
                MODCOS_MIN_MATCHED,
            )
            if sc > best:
                best = sc
    return float(best)


def _enumerate_one_query(qi: int) -> dict[str, Any]:
    """Single-pass exact-mass inverse-delta 1-step VNP enumeration for query `qi`,
    tracking exact leak-free `base`, `3a`, and `3b` parent stats and `ps_modcos`."""
    from rdkit import DataStructs, RDLogger

    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    sh = _SH
    mq = float(sh["q_blind_mass"][qi])
    ppm_lo = float(sh["ppm_lo"])
    ppm_hi = float(sh["ppm_hi"])
    excl_3a: frozenset[str] = sh["q_excl_3a"][qi]
    q_smi: str = sh["q_true_smiles"][qi]
    q_fp = BAD.morgan2048_fp(q_smi)
    assert q_fp is not None, f"Query {qi} has invalid primary_smiles for Morgan-2048 FP!"

    p_mass: np.ndarray = sh["p_mass"]
    p_fk: np.ndarray = sh["p_fk"]
    p_ck: list[str] = sh["p_ck"]
    p_ik: list[str] = sh["p_ik"]
    p_smi: list[str] = sh["p_smi"]
    p_coco: np.ndarray = sh["p_coco"]
    p_lib: np.ndarray = sh["p_lib"]
    p_lib_kidx: np.ndarray = sh["p_lib_kidx"]
    rxn_logodds: np.ndarray = sh["rxn_logodds"]

    dm_lo = mq * ppm_lo * 1e-6
    dm_hi = mq * ppm_hi * 1e-6

    # Per-query memo tables over matched parent rows
    p_elig_cache: dict[int, tuple[bool, bool]] = {}  # pidx -> (ok_3a, ok_3b)
    p_modcos_cache: dict[int, float] = {}  # pidx -> ps_modcos(q, p)
    p_mol_cache: dict[int, Any] = {}
    p_counts_cache: dict[int, np.ndarray] = {}

    # Product aggregation keyed by canonical stereo-free product SMILES:
    # [fk, mass_err_ppm,
    #  par_set_base, par_set_3a, par_set_3b,
    #  ps_base, ps_3a, ps_3b,
    #  lo_base, lo_3a, lo_3b,
    #  coco_base, coco_3a, coco_3b, lib_base, lib_3a, lib_3b,
    #  best_rxn_base, best_rxn_3a, best_rxn_3b,
    #  best_par_base, best_par_3a, best_par_3b,
    #  best_key_base, best_key_3a, best_key_3b]
    agg: dict[str, list[Any]] = {}
    n_parents_window = 0
    n_parents_rxn_tried = 0
    n_3a_excluded_parents = 0
    n_3b_excluded_parents = 0
    max_surviving_3b_tanimoto = 0.0
    seen_p_window: set[int] = set()

    for di in range(len(UNIQUE_DELTAS)):
        dm = float(DELTA_MASSES[di])
        lo = mq - dm - dm_lo
        hi = mq - dm + dm_hi
        if hi <= 0.0:
            continue
        i0 = int(np.searchsorted(p_mass, lo, side="left"))
        i1 = int(np.searchsorted(p_mass, hi, side="right"))
        if i1 <= i0:
            continue
        d_vec = DELTA_VECS[di]
        r_idxs = DELTA_RXN_INDICES[di]

        for pidx in range(i0, i1):
            if pidx not in seen_p_window:
                seen_p_window.add(pidx)
                n_parents_window += 1

            pc = p_counts_cache.get(pidx)
            if pc is None:
                pc = rules.unpack_keys([int(p_fk[pidx])])[0]
                p_counts_cache[pidx] = pc
            tc = pc + d_vec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            if not rules.valid(tc.reshape(1, -1))[0]:
                continue

            if pidx not in p_mol_cache:
                p_mol_cache[pidx] = VNG._prepare_parent_mol(p_smi[pidx])
            pmol = p_mol_cache[pidx]
            if pmol is None:
                continue

            elig = p_elig_cache.get(pidx)
            if elig is None:
                ck = p_ck[pidx]
                ik = p_ik[pidx]
                ok_3a = (ck not in excl_3a) and (ik not in excl_3a)
                if not ok_3a:
                    ok_3b = False
                    n_3a_excluded_parents += 1
                    n_3b_excluded_parents += 1
                else:
                    pfp = BAD.morgan2048_fp(p_smi[pidx])
                    if pfp is None:
                        ok_3b = False
                        n_3b_excluded_parents += 1
                    else:
                        sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp))
                        ok_3b = sim_t < TAU_CLUSTER
                        if ok_3b:
                            if sim_t > max_surviving_3b_tanimoto:
                                max_surviving_3b_tanimoto = sim_t
                        else:
                            n_3b_excluded_parents += 1
                elig = (ok_3a, ok_3b)
                p_elig_cache[pidx] = elig
            ok_3a, ok_3b = elig

            tc_key = int(rules.pack_keys(tc.reshape(1, -1))[0])
            prod_ppm = (float(p_mass[pidx]) + dm - mq) / mq * 1e6
            is_coco = bool(p_coco[pidx])
            is_lib = bool(p_lib[pidx])

            ps_val: float | None = None  # compute lazily only if >=1 product generated

            for ri in r_idxs:
                n_parents_rxn_tried += 1
                prods = VNG.apply_reaction_to_mol(pmol, RXNS[ri], tc, max_products=MAX_PRODUCTS_PER_PARENT)
                if not prods:
                    continue
                if ps_val is None:
                    if pidx in p_modcos_cache:
                        ps_val = p_modcos_cache[pidx]
                    else:
                        lk = int(p_lib_kidx[pidx])
                        ps_val = _ps_modcos_query_parent(qi, lk) if lk >= 0 else 0.0
                        p_modcos_cache[pidx] = ps_val

                lo_val = float(rxn_logodds[ri])
                tie_key = (ps_val, lo_val, -pidx)

                for psmi in prods:
                    rec = agg.get(psmi)
                    if rec is None:
                        rec = [
                            tc_key,
                            prod_ppm,
                            {pidx},
                            {pidx} if ok_3a else set(),
                            {pidx} if ok_3b else set(),
                            ps_val,
                            ps_val if ok_3a else 0.0,
                            ps_val if ok_3b else 0.0,
                            lo_val,
                            lo_val if ok_3a else -1e9,
                            lo_val if ok_3b else -1e9,
                            is_coco,
                            is_coco if ok_3a else False,
                            is_coco if ok_3b else False,
                            is_lib,
                            is_lib if ok_3a else False,
                            is_lib if ok_3b else False,
                            ri,
                            ri if ok_3a else -1,
                            ri if ok_3b else -1,
                            pidx,
                            pidx if ok_3a else -1,
                            pidx if ok_3b else -1,
                            tie_key,
                            tie_key if ok_3a else (-1.0, -1e9, 0),
                            tie_key if ok_3b else (-1.0, -1e9, 0),
                        ]
                        agg[psmi] = rec
                    else:
                        rec[2].add(pidx)
                        if ps_val > rec[5]:
                            rec[5] = ps_val
                        if lo_val > rec[8]:
                            rec[8] = lo_val
                        if is_coco:
                            rec[11] = True
                        if is_lib:
                            rec[14] = True
                        if tie_key > rec[23]:
                            rec[23] = tie_key
                            rec[17] = ri
                            rec[20] = pidx
                        if ok_3a:
                            rec[3].add(pidx)
                            if ps_val > rec[6]:
                                rec[6] = ps_val
                            if lo_val > rec[9]:
                                rec[9] = lo_val
                            if is_coco:
                                rec[12] = True
                            if is_lib:
                                rec[15] = True
                            if tie_key > rec[24]:
                                rec[24] = tie_key
                                rec[18] = ri
                                rec[21] = pidx
                        if ok_3b:
                            rec[4].add(pidx)
                            if ps_val > rec[7]:
                                rec[7] = ps_val
                            if lo_val > rec[10]:
                                rec[10] = lo_val
                            if is_coco:
                                rec[13] = True
                            if is_lib:
                                rec[16] = True
                            if tie_key > rec[25]:
                                rec[25] = tie_key
                                rec[19] = ri
                                rec[22] = pidx

    # Pack compact arrays for IPC return
    n_c = len(agg)
    smis_out = list(agg.keys())
    fk_out = np.empty(n_c, dtype=np.uint64)
    ppm_out = np.empty(n_c, dtype=np.float32)
    npar_base = np.empty(n_c, dtype=np.int16)
    npar_3a = np.empty(n_c, dtype=np.int16)
    npar_3b = np.empty(n_c, dtype=np.int16)
    ps_base = np.empty(n_c, dtype=np.float32)
    ps_3a = np.empty(n_c, dtype=np.float32)
    ps_3b = np.empty(n_c, dtype=np.float32)
    lo_base = np.empty(n_c, dtype=np.float32)
    lo_3a = np.empty(n_c, dtype=np.float32)
    lo_3b = np.empty(n_c, dtype=np.float32)
    coco_base = np.empty(n_c, dtype=bool)
    coco_3a = np.empty(n_c, dtype=bool)
    coco_3b = np.empty(n_c, dtype=bool)
    lib_base = np.empty(n_c, dtype=bool)
    lib_3a = np.empty(n_c, dtype=bool)
    lib_3b = np.empty(n_c, dtype=bool)
    rxn_base = np.empty(n_c, dtype=np.int16)
    rxn_3a = np.empty(n_c, dtype=np.int16)
    rxn_3b = np.empty(n_c, dtype=np.int16)
    par_base = np.empty(n_c, dtype=np.int32)
    par_3a = np.empty(n_c, dtype=np.int32)
    par_3b = np.empty(n_c, dtype=np.int32)

    for idx_c, psmi in enumerate(smis_out):
        r = agg[psmi]
        fk_out[idx_c] = r[0]
        ppm_out[idx_c] = r[1]
        npar_base[idx_c] = min(32767, len(r[2]))
        npar_3a[idx_c] = min(32767, len(r[3]))
        npar_3b[idx_c] = min(32767, len(r[4]))
        ps_base[idx_c] = r[5]
        ps_3a[idx_c] = r[6]
        ps_3b[idx_c] = r[7]
        lo_base[idx_c] = r[8]
        lo_3a[idx_c] = r[9] if r[3] else 0.0
        lo_3b[idx_c] = r[10] if r[4] else 0.0
        coco_base[idx_c] = r[11]
        coco_3a[idx_c] = r[12]
        coco_3b[idx_c] = r[13]
        lib_base[idx_c] = r[14]
        lib_3a[idx_c] = r[15]
        lib_3b[idx_c] = r[16]
        rxn_base[idx_c] = r[17]
        rxn_3a[idx_c] = r[18]
        rxn_3b[idx_c] = r[19]
        par_base[idx_c] = r[20]
        par_3a[idx_c] = r[21]
        par_3b[idx_c] = r[22]

    return {
        "qi": qi,
        "seconds": time.perf_counter() - t0,
        "n_parents_window": n_parents_window,
        "n_parents_rxn_tried": n_parents_rxn_tried,
        "n_3a_excluded_parents": n_3a_excluded_parents,
        "n_3b_excluded_parents": n_3b_excluded_parents,
        "max_surviving_3b_tanimoto": max_surviving_3b_tanimoto,
        "smiles": smis_out,
        "fk": fk_out,
        "ppm": ppm_out,
        "npar_base": npar_base,
        "npar_3a": npar_3a,
        "npar_3b": npar_3b,
        "ps_base": ps_base,
        "ps_3a": ps_3a,
        "ps_3b": ps_3b,
        "lo_base": lo_base,
        "lo_3a": lo_3a,
        "lo_3b": lo_3b,
        "coco_base": coco_base,
        "coco_3a": coco_3a,
        "coco_3b": coco_3b,
        "lib_base": lib_base,
        "lib_3a": lib_3a,
        "lib_3b": lib_3b,
        "rxn_base": rxn_base,
        "rxn_3a": rxn_3a,
        "rxn_3b": rxn_3b,
        "par_base": par_base,
        "par_3a": par_3a,
        "par_3b": par_3b,
    }


# ---------------------------------------------------------------------------
# Convex Non-Negative 5-Fold OOF Weight Fitting (Listwise Softmax CE, w >= 0)
# ---------------------------------------------------------------------------

def fit_nonneg_listwise_weights(
    feats: np.ndarray,
    is_ans: np.ndarray,
    mol_ids: np.ndarray,
    train_mol_mask: np.ndarray,
    *,
    l2_reg: float = 1e-3,
    init_w: tuple[float, ...] = (1.0, 0.5, 2.0, 0.25, 0.6),
) -> np.ndarray:
    """Fit non-negative weights `w >= 0` (`w[0]` anchored >= 0.05) on `train_mol_mask`
    queries via strictly convex L2-regularized listwise softmax cross-entropy."""
    # Pre-slice per training query that has >=1 answer and >=2 candidates
    order = np.argsort(mol_ids, kind="mergesort")
    m_sorted = mol_ids[order]
    cuts = np.flatnonzero(np.r_[True, m_sorted[1:] != m_sorted[:-1], True]) if len(m_sorted) else np.zeros(1, np.int64)

    q_xs: list[np.ndarray] = []
    q_ans_masks: list[np.ndarray] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        rows = order[a:b]
        mi = int(mol_ids[rows[0]])
        if not train_mol_mask[mi] or len(rows) < 2:
            continue
        am = is_ans[rows]
        if not am.any() or am.all():
            continue
        q_xs.append(feats[rows].astype(np.float64, copy=False))
        q_ans_masks.append(am)

    if not q_xs:
        return np.asarray(init_w, dtype=np.float64)

    inv_nq = 1.0 / float(len(q_xs))

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        loss = 0.0
        grad = np.zeros_like(w)
        for x, am in zip(q_xs, q_ans_masks):
            s = x @ w
            mx = float(s.max())
            ex = np.exp(np.clip(s - mx, -500.0, 0.0))
            z_all = float(ex.sum())
            p_all = ex / z_all

            ex_pos = ex[am]
            z_pos = float(ex_pos.sum())
            loss -= math.log(max(z_pos, 1e-300)) - math.log(max(z_all, 1e-300))

            p_pos = ex_pos / max(z_pos, 1e-300)
            mu_all = p_all @ x
            mu_pos = p_pos @ x[am]
            grad += (mu_all - mu_pos)

        loss = loss * inv_nq + 0.5 * l2_reg * float(np.dot(w, w))
        grad = grad * inv_nq + l2_reg * w
        return loss, grad

    bounds = [(0.0, 20.0)] * feats.shape[1]
    res = minimize(
        _loss_and_grad,
        np.asarray(init_w, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 200, "ftol": 1e-10},
    )
    w_opt = np.maximum(res.x.astype(np.float64), 0.0)
    # Normalize scale so w[0] (z_ens4) = 1.0 when positive for easy interpretability
    if w_opt[0] > 1e-6:
        w_opt = w_opt / w_opt[0]
    return w_opt


# ---------------------------------------------------------------------------
# Evaluation helpers: Exact Tautomer-Canonical Top-K Recall & MRR@25
# ---------------------------------------------------------------------------

def _zscore_per_query(vals: np.ndarray, q_ids: np.ndarray, n_q: int) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float64)
    if len(vals) == 0:
        return out
    fin = np.isfinite(vals)
    if not fin.any():
        return out
    qf = q_ids[fin]
    vf = vals[fin].astype(np.float64, copy=False)
    cnt = np.bincount(qf, minlength=n_q).astype(np.float64)
    mu = np.bincount(qf, weights=vf, minlength=n_q) / np.maximum(cnt, 1.0)
    diff = vf - mu[qf]
    var = np.bincount(qf, weights=diff * diff, minlength=n_q) / np.maximum(cnt, 1.0)
    sd = np.sqrt(np.maximum(var, 0.0))
    ok = (cnt >= 2.0) & (sd > 1e-12)
    out[fin] = np.where(ok[qf], diff / np.where(ok[qf], sd[qf], 1.0), 0.0)
    return out


def eval_ablation_dedup(
    scores: np.ndarray,
    q_ids: np.ndarray,
    row_uids: np.ndarray,
    is_ans_row: np.ndarray,
    n_q: int,
    uid_to_compkey: dict[int, str],
    q_accepted_sets: list[frozenset[str]],
    cohort_masks: dict[str, np.ndarray],
    *,
    top_pre_dedup: int = 100,
    top_post_dedup: int = 50,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate exact tautomer-canonicalized Recall@{pool,1,5,10,25,40,50} and MRR@25
    by cohort. Returns (metrics_by_cohort, per_query_mrr25)."""
    n_rows = len(scores)
    pool_hit = np.zeros(n_q, dtype=bool)
    first_rank = np.zeros(n_q, dtype=np.int32)  # 0 = not in top-50

    if n_rows > 0:
        # Pool recall (exact across all candidates in window)
        ans_qs = np.unique(q_ids[is_ans_row])
        pool_hit[ans_qs] = True

        # Group by query and sort Top-100 descending by score (deterministic tie-break on uid)
        order = np.lexsort((row_uids, -np.nan_to_num(scores, nan=-1e30), q_ids))
        q_ord = q_ids[order]
        cuts = np.flatnonzero(np.r_[True, q_ord[1:] != q_ord[:-1], True])
        for a, b in zip(cuts[:-1], cuts[1:]):
            rows = order[a : min(b, a + top_pre_dedup)]
            qi = int(q_ids[rows[0]])
            acc = q_accepted_sets[qi]
            seen_ck: set[str] = set()
            rank_i = 0
            for r in rows:
                uid = int(row_uids[r])
                ck = uid_to_compkey.get(uid) or f"__UID_{uid}"
                if ck in seen_ck:
                    continue
                seen_ck.add(ck)
                rank_i += 1
                if ck in acc or bool(is_ans_row[r]):
                    first_rank[qi] = rank_i
                    break
                if rank_i >= top_post_dedup:
                    break

    rr25 = np.where((first_rank >= 1) & (first_rank <= 25), 1.0 / np.maximum(first_rank, 1), 0.0)
    by_cohort: dict[str, Any] = {}
    for cname, cmask in cohort_masks.items():
        n_c = int(cmask.sum())
        if n_c == 0:
            by_cohort[cname] = {"n": 0}
            continue
        fr_c = first_rank[cmask]
        ph_c = pool_hit[cmask]
        rec_entry: dict[str, Any] = {
            "n": n_c,
            "recall_pool": round(float(ph_c.mean()), 5),
            "hits_pool": int(ph_c.sum()),
            "mrr_at_25": round(float(rr25[cmask].mean()), 5),
        }
        for k in (1, 5, 10, 25, 40, 50):
            hk = (fr_c >= 1) & (fr_c <= k)
            rec_entry[f"recall_at_{k}"] = round(float(hk.mean()), 5)
            rec_entry[f"hits_at_{k}"] = int(hk.sum())
        by_cohort[cname] = rec_entry
    return by_cohort, rr25


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--torch-threads", type=int, default=16)
    ap.add_argument("--ppm-lo", type=float, default=5.0)
    ap.add_argument("--ppm-hi", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=0, help="Debug limit on #queries (0 = all 1,175)")
    args = ap.parse_args()

    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Warm up Numba kernel BEFORE fork
    _ = _cons_shifted_modcos_one(
        np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        14.01565,
        MODCOS_TOL_DA,
        MODCOS_MIN_MATCHED,
    )

    log("Loading Step 1 & Step 2 artifacts...")
    parents = pq.read_table(OUT_DIR / "clean_parents.parquet").to_pandas()
    queries = pq.read_table(OUT_DIR / "queries_dev23.parquet").to_pandas()
    if args.limit > 0:
        queries = queries.iloc[: args.limit].reset_index(drop=True)
        queries["query_idx"] = np.arange(len(queries), dtype=np.int32)
    n_q = len(queries)

    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())
    assert (queries["board_split"] == "dev_2_3").all(), "LEAK: non-dev_2_3 query in Step 3!"
    prot_keys = BAD.load_final_slice_t1_keys()
    assert int(parents["comp_key"].isin(prot_keys).sum()) == 0, "LEAK: final_slice_t1 comp_key in parents!"
    assert int(parents["ik14"].isin(prot_keys).sum()) == 0, "LEAK: final_slice_t1 ik14 in parents!"

    rxn_lo_data = json.loads((OUT_DIR / "rxn_logodds.json").read_text(encoding="utf-8"))
    rxn_logodds = np.array([float(rxn_lo_data["logodds"][r.name]) for r in RXNS], dtype=np.float64)

    with np.load(OUT_DIR / "lib_consensus.npz", allow_pickle=False) as lz:
        lib_ck_list = [x.decode("ascii") for x in lz["comp_keys"].tolist()]
        l_off = lz["key_offsets"].copy()
        l_add = lz["entry_adduct_id"].copy()
        l_prec = lz["entry_prec_mz"].copy()
        l_poff = lz["peak_offsets"].copy()
        l_pmz = lz["peak_mz"].copy()
        l_pit = lz["peak_it"].copy()

    with np.load(OUT_DIR / "query_consensus.npz", allow_pickle=False) as qz:
        q_off = qz["query_offsets"].copy()
        q_add = qz["entry_adduct_id"].copy()
        q_prec = qz["entry_prec_mz"].copy()
        q_poff = qz["peak_offsets"].copy()
        q_pmz = qz["peak_mz"].copy()
        q_pit = qz["peak_it"].copy()

    with np.load(OUT_DIR / "query_ens4_embs.npz", allow_pickle=False) as ez:
        q_embs = ez["q_embs"].copy()
        spec_weight = ez["spec_weight"].copy()
        spec_has_peaks = ez["spec_has_peaks"].copy()
        spec_finite = ez["spec_finite"].copy()
        mol_spec_offsets = ez["mol_spec_offsets"].copy()
        lse_tau = float(ez["lse_tau"])
        ranker_files = [x.decode("ascii") for x in ez["ranker_files"].tolist()]
        ranker_shas = [x.decode("ascii") for x in ez["ranker_sha256s"].tolist()]

    with np.load(OUT_DIR / "query_w13c1_h1.npz", allow_pickle=False) as wz:
        q_h1_logits = wz["fp_logits"].copy()

    lib_ck_to_idx = {ck: i for i, ck in enumerate(lib_ck_list)}
    p_ck = parents["comp_key"].astype(str).tolist()
    p_ik = parents["ik14"].astype(str).tolist()
    p_smi = parents["smiles"].astype(str).tolist()
    p_mass = parents["exact_mass"].to_numpy(dtype=np.float64)
    p_fk = parents["formula_key"].to_numpy(dtype=np.uint64)
    p_coco = parents["in_coconut"].to_numpy(dtype=bool)
    p_lib = parents["in_lib"].to_numpy(dtype=bool)
    p_lib_kidx = np.array([lib_ck_to_idx.get(ck, -1) for ck in p_ck], dtype=np.int32)
    assert np.all(np.diff(p_mass) >= -1e-12), "clean_parents.parquet must be sorted ascending by exact_mass!"

    # Build per-query exclusion sets (accepted_keys + primary_key + primary_plain_ik14)
    q_excl_3a: list[frozenset[str]] = []
    q_accepted_sets: list[frozenset[str]] = []
    q_true_fks: list[set[int]] = []
    for r in queries.itertuples(index=False):
        acc = {str(r.primary_key)}
        if r.accepted_keys_csv:
            for k in str(r.accepted_keys_csv).split(","):
                k = k.strip()
                if k:
                    acc.add(k)
        q_accepted_sets.append(frozenset(acc))
        excl = set(acc)
        if getattr(r, "primary_plain_ik14", ""):
            excl.add(str(r.primary_plain_ik14))
        q_excl_3a.append(frozenset(excl))

        fks = set()
        if int(r.true_formula_key) > 0:
            fks.add(int(r.true_formula_key))
        if r.formula:
            parsed = rules.parse_formula(str(r.formula))
            if parsed is not None:
                fks.add(int(rules.pack_keys(parsed.reshape(1, -1))[0]))
        q_true_fks.append(fks)

    # ------------------------------------------------------------------
    # Stage 3A: Parallel Exact-Mass Inverse-Delta 1-Step VNP Enumeration
    # ------------------------------------------------------------------
    global _SH
    _SH = {
        "q_blind_mass": queries["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_excl_3a": q_excl_3a,
        "q_true_smiles": queries["primary_smiles"].astype(str).tolist(),
        "ppm_lo": float(args.ppm_lo),
        "ppm_hi": float(args.ppm_hi),
        "p_mass": p_mass,
        "p_fk": p_fk,
        "p_ck": p_ck,
        "p_ik": p_ik,
        "p_smi": p_smi,
        "p_coco": p_coco,
        "p_lib": p_lib,
        "p_lib_kidx": p_lib_kidx,
        "rxn_logodds": rxn_logodds,
        "l_off": l_off,
        "l_add": l_add,
        "l_prec": l_prec,
        "l_poff": l_poff,
        "l_pmz": l_pmz,
        "l_pit": l_pit,
        "q_off": q_off,
        "q_add": q_add,
        "q_prec": q_prec,
        "q_poff": q_poff,
        "q_pmz": q_pmz,
        "q_pit": q_pit,
    }

    log(
        f"Stage 3A: Enumerating exact-mass inverse-delta 1-step VNP window "
        f"[-{args.ppm_lo}, +{args.ppm_hi}] ppm across {n_q:,} queries ({args.workers} workers)..."
    )
    t_enum = time.time()
    q_results: list[dict[str, Any] | None] = [None] * n_q
    n_done = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for res in ex.map(_enumerate_one_query, range(n_q), chunksize=4):
            q_results[int(res["qi"])] = res
            n_done += 1
            if n_done % 100 == 0 or n_done == n_q:
                el = time.time() - t_enum
                log(f"  enumerated {n_done}/{n_q} queries in {el:.1f}s ({el / n_done:.3f}s wall/mol)")

    enum_wall_s = time.time() - t_enum
    per_q_cpu_s = np.array([float(r["seconds"]) for r in q_results], dtype=np.float64)
    n_prods_base_per_q = np.array([int((r["npar_base"] > 0).sum()) for r in q_results], dtype=np.int32)
    n_prods_3a_per_q = np.array([int((r["npar_3a"] > 0).sum()) for r in q_results], dtype=np.int32)
    n_prods_3b_per_q = np.array([int((r["npar_3b"] > 0).sum()) for r in q_results], dtype=np.int32)
    n_prods_m5p4_3a_per_q = np.array(
        [int(((r["npar_3a"] > 0) & (r["ppm"] >= -5.0) & (r["ppm"] <= 4.0)).sum()) for r in q_results],
        dtype=np.int32,
    )
    tot_3a_excl_p = int(sum(r["n_3a_excluded_parents"] for r in q_results))
    tot_3b_excl_p = int(sum(r["n_3b_excluded_parents"] for r in q_results))
    max_surv_3b_tan = float(max(r["max_surviving_3b_tanimoto"] for r in q_results))
    assert max_surv_3b_tan < TAU_CLUSTER, f"LEAK: surviving 3B parent has Tanimoto {max_surv_3b_tan} >= {TAU_CLUSTER}!"
    log(
        f"Stage 3A done in {enum_wall_s:.1f}s wall | 1-core median={np.median(per_q_cpu_s):.3f}s/mol, "
        f"mean={np.mean(per_q_cpu_s):.3f}s/mol | products/mol (3A [-5,+5]): "
        f"med={int(np.median(n_prods_3a_per_q))}, mean={np.mean(n_prods_3a_per_q):.1f}, "
        f"p90={int(np.quantile(n_prods_3a_per_q, 0.9))}, max={int(n_prods_3a_per_q.max())}"
    )
    log(
        f"  3A [-5,+4] products/mol: med={int(np.median(n_prods_m5p4_3a_per_q))}, "
        f"mean={np.mean(n_prods_m5p4_3a_per_q):.1f}, p90={int(np.quantile(n_prods_m5p4_3a_per_q, 0.9))} | "
        f"dynamic excluded parents: 3A={tot_3a_excl_p:,}, 3B={tot_3b_excl_p:,}"
    )

    # Free fork-shared refs
    _SH.clear()

    # Flatten all (query, candidate) rows & deduplicate product SMILES across queries
    t_flat = time.time()
    n_tot = int(sum(len(r["smiles"]) for r in q_results))
    log(f"Flattening {n_tot:,} (query, product) candidate pairs...")

    smi_to_uid: dict[str, int] = {}
    unique_smiles: list[str] = []

    row_q = np.empty(n_tot, dtype=np.int32)
    row_uid = np.empty(n_tot, dtype=np.int32)
    row_fk = np.empty(n_tot, dtype=np.uint64)
    row_ppm = np.empty(n_tot, dtype=np.float32)
    npar_base = np.empty(n_tot, dtype=np.int16)
    npar_3a = np.empty(n_tot, dtype=np.int16)
    npar_3b = np.empty(n_tot, dtype=np.int16)
    ps_base = np.empty(n_tot, dtype=np.float32)
    ps_3a = np.empty(n_tot, dtype=np.float32)
    ps_3b = np.empty(n_tot, dtype=np.float32)
    lo_base = np.empty(n_tot, dtype=np.float32)
    lo_3a = np.empty(n_tot, dtype=np.float32)
    lo_3b = np.empty(n_tot, dtype=np.float32)
    coco_base = np.empty(n_tot, dtype=bool)
    coco_3a = np.empty(n_tot, dtype=bool)
    coco_3b = np.empty(n_tot, dtype=bool)
    lib_base = np.empty(n_tot, dtype=bool)
    lib_3a = np.empty(n_tot, dtype=bool)
    lib_3b = np.empty(n_tot, dtype=bool)
    rxn_base = np.empty(n_tot, dtype=np.int16)
    rxn_3a = np.empty(n_tot, dtype=np.int16)
    rxn_3b = np.empty(n_tot, dtype=np.int16)
    par_base = np.empty(n_tot, dtype=np.int32)
    par_3a = np.empty(n_tot, dtype=np.int32)
    par_3b = np.empty(n_tot, dtype=np.int32)
    cand_matches_true_fk = np.zeros(n_tot, dtype=bool)

    cur = 0
    for qi, r in enumerate(q_results):
        nc = len(r["smiles"])
        if nc == 0:
            q_results[qi] = None
            continue
        sl = slice(cur, cur + nc)
        row_q[sl] = qi
        uids = np.empty(nc, dtype=np.int32)
        for j, s in enumerate(r["smiles"]):
            u = smi_to_uid.get(s)
            if u is None:
                u = len(unique_smiles)
                smi_to_uid[s] = u
                unique_smiles.append(s)
            uids[j] = u
        row_uid[sl] = uids
        row_fk[sl] = r["fk"]
        row_ppm[sl] = r["ppm"]
        npar_base[sl] = r["npar_base"]
        npar_3a[sl] = r["npar_3a"]
        npar_3b[sl] = r["npar_3b"]
        ps_base[sl] = r["ps_base"]
        ps_3a[sl] = r["ps_3a"]
        ps_3b[sl] = r["ps_3b"]
        lo_base[sl] = r["lo_base"]
        lo_3a[sl] = r["lo_3a"]
        lo_3b[sl] = r["lo_3b"]
        coco_base[sl] = r["coco_base"]
        coco_3a[sl] = r["coco_3a"]
        coco_3b[sl] = r["coco_3b"]
        lib_base[sl] = r["lib_base"]
        lib_3a[sl] = r["lib_3a"]
        lib_3b[sl] = r["lib_3b"]
        rxn_base[sl] = r["rxn_base"]
        rxn_3a[sl] = r["rxn_3a"]
        rxn_3b[sl] = r["rxn_3b"]
        par_base[sl] = r["par_base"]
        par_3a[sl] = r["par_3a"]
        par_3b[sl] = r["par_3b"]

        tfks = q_true_fks[qi]
        if tfks:
            fka = r["fk"]
            m_tfk = np.zeros(nc, dtype=bool)
            for tfk in tfks:
                m_tfk |= fka == np.uint64(tfk)
            cand_matches_true_fk[sl] = m_tfk
        else:
            cand_matches_true_fk[sl] = True

        cur += nc
        q_results[qi] = None

    del q_results, smi_to_uid
    n_uniq = len(unique_smiles)
    log(
        f"Flattened {n_tot:,} pairs -> {n_uniq:,} unique product SMILES in {time.time() - t_flat:.1f}s "
        f"(true-formula rows for exact pool recall check: {int(cand_matches_true_fk.sum()):,})"
    )

    # ------------------------------------------------------------------
    # Stage 3B: Batched `ens4` (lse_v1) + `W13-C1 H1` Scoring on CPU
    # ------------------------------------------------------------------
    t_score = time.time()
    torch.set_num_threads(args.torch_threads)
    log(f"Stage 3B: Loading 4 production ens4 checkpoints ({args.torch_threads} torch threads)...")
    rankers = [
        contrastive.Ranker(
            RANKER_DIR / fn,
            threads=args.torch_threads,
            expected_sha256=sha,
            device="cpu",
            log=lambda *_: None,
        )
        for fn, sha in zip(ranker_files, ranker_shas)
    ]

    # Precompute used-spectrum masks per (ckpt, query)
    used_masks: list[list[np.ndarray]] = []
    for ci in range(4):
        um_c: list[np.ndarray] = []
        for qi in range(n_q):
            sa, sb = int(mol_spec_offsets[qi]), int(mol_spec_offsets[qi + 1])
            um_c.append(contrastive.used_spectra(spec_has_peaks[sa:sb], spec_finite[ci, sa:sb]))
        used_masks.append(um_c)

    # Sort flattened rows by uid for chunked scoring
    by_uid = np.argsort(row_uid, kind="mergesort")
    uid_starts = np.searchsorted(row_uid[by_uid], np.arange(n_uniq + 1))

    raw_ens4_ckpt = np.full((4, n_tot), np.nan, dtype=np.float64)
    raw_h1 = np.full(n_tot, np.nan, dtype=np.float64)

    chunk_u = 65536
    fp_batch = 4096
    t_feat_acc = 0.0
    t_emb_acc = 0.0
    t_dot_acc = 0.0

    for a in range(0, n_uniq, chunk_u):
        b = min(a + chunk_u, n_uniq)
        m_chunk = b - a
        t1 = time.time()
        feat = fast_chem.batch_tier1_featurize(
            unique_smiles[a:b],
            include_compkey=False,
            n_threads=args.torch_threads,
        )
        e_lens, e_idx, e_cnt = feat["ens4"]
        fp_packed, fp_ok = feat["fp5286"]
        e_ok = e_lens >= 0
        e_off = np.r_[0, np.cumsum(np.maximum(e_lens, 0))]
        t_feat_acc += time.time() - t1

        # Embed chunk structures across all 4 ens4 checkpoints using 4,096 dense mini-batches
        t2 = time.time()
        embs = np.empty((4, m_chunk, 1024), dtype=np.float32)
        for s0 in range(0, m_chunk, fp_batch):
            s1 = min(s0 + fp_batch, m_chunk)
            bs = s1 - s0
            dense = np.zeros((bs, 4096), dtype=np.float32)
            for loc in range(bs):
                gi = s0 + loc
                if e_ok[gi]:
                    p0, p1 = int(e_off[gi]), int(e_off[gi + 1])
                    if p1 > p0:
                        dense[loc, e_idx[p0:p1]] = e_cnt[p0:p1]
            for ci, rk in enumerate(rankers):
                embs[ci, s0:s1] = rk.embed_dense(dense, batch_size=bs)
        if not e_ok.all():
            embs[:, ~e_ok, :] = np.nan
        t_emb_acc += time.time() - t2

        # Dot with query embeddings & W13-C1 H1 logits for all rows referencing [a, b)
        t3 = time.time()
        rows_c = by_uid[int(uid_starts[a]) : int(uid_starts[b])]
        if len(rows_c) > 0:
            rows_c = rows_c[np.argsort(row_q[rows_c], kind="mergesort")]
            q_c = row_q[rows_c]
            seg = np.flatnonzero(np.r_[True, q_c[1:] != q_c[:-1], True])
            for lo_s, hi_s in zip(seg[:-1], seg[1:]):
                rr = rows_c[lo_s:hi_s]
                qi = int(q_c[lo_s])
                loc_u = row_uid[rr] - a
                sa, sb = int(mol_spec_offsets[qi]), int(mol_spec_offsets[qi + 1])
                w_q = spec_weight[sa:sb]

                for ci in range(4):
                    use = used_masks[ci][qi]
                    if use.any():
                        sims_all = q_embs[ci, sa:sb] @ embs[ci, loc_u].T
                        raw_ens4_ckpt[ci, rr] = contrastive.weighted_lse(
                            sims_all[use], w_q[use], lse_tau
                        )

                # W13-C1 H1 dot product via C++ tzcnt packed bit-scan
                h1_s = fast_chem.score_fp5286_packed(fp_packed[loc_u], q_h1_logits[qi], n_threads=1)
                ok_u = fp_ok[loc_u]
                if not ok_u.all():
                    h1_s = np.where(ok_u, h1_s, np.nan)
                raw_h1[rr] = h1_s
        t_dot_acc += time.time() - t3
        log(
            f"  scored {b:,}/{n_uniq:,} unique SMILES "
            f"(feat={t_feat_acc:.1f}s, emb={t_emb_acc:.1f}s, dot={t_dot_acc:.1f}s)"
        )

    del rankers, by_uid, uid_starts
    score_wall_s = time.time() - t_score
    log(f"Stage 3B complete in {score_wall_s:.1f}s (finite ens4={int(np.isfinite(raw_ens4_ckpt[0]).sum()):,}/{n_tot:,}, h1={int(np.isfinite(raw_h1).sum()):,}/{n_tot:,})")

    # ------------------------------------------------------------------
    # Stage 3C: Exact Raw-Pool Truth Match + Per-Condition Z-Scoring +
    #           5-Fold OOF Non-Negative Weights + Tautomer-Canonical Top-50
    # ------------------------------------------------------------------
    t_eval = time.time()
    # Compute exact comp_key for all true-formula candidate SMILES (exact raw pool recall!)
    tfk_uids = sorted(set(row_uid[cand_matches_true_fk].tolist()))
    log(f"Computing exact competition_keys for {len(tfk_uids):,} unique true-formula SMILES ({args.torch_threads} C++ threads)...")
    t_ck1 = time.time()
    uid_to_ck: dict[int, str] = {}
    ck_chunk = 100_000
    for ca in range(0, len(tfk_uids), ck_chunk):
        cb = min(ca + ck_chunk, len(tfk_uids))
        sub_u = tfk_uids[ca:cb]
        ck_list = fast_chem.batch_competition_keys([unique_smiles[u] for u in sub_u], n_threads=args.torch_threads)
        for u, ck in zip(sub_u, ck_list):
            if ck:
                uid_to_ck[u] = ck
        if cb == len(tfk_uids) or (cb % 200_000 == 0):
            log(f"  true-formula comp_keys: {cb:,}/{len(tfk_uids):,} ({time.time() - t_ck1:.1f}s)")
    log(f"  computed {len(uid_to_ck):,} true-formula comp_keys in {time.time() - t_ck1:.1f}s")

    is_ans_all = np.zeros(n_tot, dtype=bool)
    tfk_rows = np.flatnonzero(cand_matches_true_fk)
    for r in tfk_rows.tolist():
        ck = uid_to_ck.get(int(row_uid[r]))
        if ck is not None and ck in q_accepted_sets[int(row_q[r])]:
            is_ans_all[r] = True
    log(f"Exact raw pool answer matches: {int(is_ans_all.sum()):,} rows across {len(np.unique(row_q[is_ans_all]))} queries")

    # Cohort masks on the 1,175 dev_2_3 queries
    ds_arr = queries["dataset"].astype(str).to_numpy()
    st_arr = queries["stratum_source"].astype(str).to_numpy()
    fold_arr = queries["fold"].astype(str).to_numpy()
    cohort_masks: dict[str, np.ndarray] = {
        "overall_dev_2_3": np.ones(n_q, dtype=bool),
        "enveda_natural_products": ds_arr == "enveda_natural_products",
        "timsbench_plant_standards": ds_arr == "timsbench_plant_standards",
        "gnps_timstof_stress": ds_arr == "gnps_timstof_stress",
        "gnps_timstof_coconut": st_arr == "gnps_timstof_coconut",
        "gnps_timstof_np_analog": st_arr == "gnps_timstof_np_analog",
    }

    # Pre-compute per-condition scores & collect ALL Top-100 UIDs across all ablations for exact comp_key dedup
    cond_data: dict[str, dict[str, Any]] = {}
    top100_uids_needed: set[int] = set()
    uniq_folds = sorted(set(fold_arr.tolist()))

    cond_specs = [
        ("base", npar_base, ps_base, lo_base, rxn_base, par_base),
        ("3a", npar_3a, ps_3a, lo_3a, rxn_3a, par_3a),
        ("3b", npar_3b, ps_3b, lo_3b, rxn_3b, par_3b),
    ]
    fixed_w = np.array([1.0, 0.5, 2.0, 0.25, 0.6], dtype=np.float64)

    for cname, npar_c, ps_c, lo_c, rxn_c, par_c in cond_specs:
        elig = npar_c > 0
        idx_e = np.flatnonzero(elig)
        q_e = row_q[idx_e]
        uid_e = row_uid[idx_e]
        ans_e = is_ans_all[idx_e]

        # Exact production zscore_mean across 4 ens4 checkpoints STRICTLY inside this condition's eligible pool
        if len(idx_e) > 0:
            ens4_e = rank_scorers.combine_checkpoint_cosines(
                [raw_ens4_ckpt[ci, idx_e] for ci in range(4)],
                q_e,
                mode="zscore_mean",
            )
            h1_e = raw_h1[idx_e]
            z_ens4_e = _zscore_per_query(ens4_e, q_e, n_q)
            z_h1_e = _zscore_per_query(h1_e, q_e, n_q)
        else:
            ens4_e = np.zeros(0, dtype=np.float64)
            h1_e = np.zeros(0, dtype=np.float64)
            z_ens4_e = np.zeros(0, dtype=np.float64)
            z_h1_e = np.zeros(0, dtype=np.float64)

        ps_e = ps_c[idx_e].astype(np.float64)
        lo_e = lo_c[idx_e].astype(np.float64)
        lnpar_e = np.log1p(npar_c[idx_e].astype(np.float64))
        X_e = np.column_stack([z_ens4_e, z_h1_e, ps_e, lo_e, lnpar_e]) if len(idx_e) else np.zeros((0, 5), dtype=np.float64)

        # Ablation scores
        sc_z_ens4 = z_ens4_e
        sc_z_h1 = z_h1_e
        sc_ps = ps_e
        sc_ens4_ps_fixed = z_ens4_e + 2.0 * ps_e
        sc_all_fixed = X_e @ fixed_w

        # Strict 5-fold OOF non-negative weights (w >= 0) fitted strictly on fold != f
        sc_all_oof5 = np.zeros(len(idx_e), dtype=np.float64)
        sc_ens4_ps_oof5 = np.zeros(len(idx_e), dtype=np.float64)
        oof_weights_by_fold: dict[str, list[float]] = {}
        oof_ens4_ps_by_fold: dict[str, list[float]] = {}

        for f in uniq_folds:
            tr_m = fold_arr != f
            te_m = fold_arr == f
            w_f = fit_nonneg_listwise_weights(X_e, ans_e, q_e, tr_m, l2_reg=1e-3, init_w=tuple(fixed_w))
            oof_weights_by_fold[f] = [round(float(v), 5) for v in w_f]
            # Also fit 2-feature OOF for (z_ens4, ps_modcos)
            w_2 = fit_nonneg_listwise_weights(X_e[:, [0, 2]], ans_e, q_e, tr_m, l2_reg=1e-3, init_w=(1.0, 2.0))
            oof_ens4_ps_by_fold[f] = [round(float(v), 5) for v in w_2]
            if len(idx_e):
                in_te = te_m[q_e]
                sc_all_oof5[in_te] = X_e[in_te] @ w_f
                sc_ens4_ps_oof5[in_te] = X_e[in_te][:, [0, 2]] @ w_2

        # Also check strict [-5, +4] ppm sub-window (M_p in [M_q - dm_r - 5ppm, M_q - dm_r + 4ppm])
        ppm_e = row_ppm[idx_e]
        in_m5p4 = (ppm_e >= -5.0) & (ppm_e <= 4.0)

        ablations = {
            "z_ens4_only": sc_z_ens4,
            "z_h1_only": sc_z_h1,
            "ps_modcos_only": sc_ps,
            "z_ens4_plus_ps_fixed": sc_ens4_ps_fixed,
            "z_ens4_plus_ps_oof5": sc_ens4_ps_oof5,
            "all_fixed": sc_all_fixed,
            "all_oof5": sc_all_oof5,
        }

        # Collect all Top-100 UIDs across all ablations for exact comp_key computation
        if len(idx_e):
            for sc_arr in ablations.values():
                ord_a = np.lexsort((uid_e, -np.nan_to_num(sc_arr, nan=-1e30), q_e))
                qo = q_e[ord_a]
                cuts = np.flatnonzero(np.r_[True, qo[1:] != qo[:-1], True])
                for ca, cb in zip(cuts[:-1], cuts[1:]):
                    top_slice = ord_a[ca : min(cb, ca + 100)]
                    for u in uid_e[top_slice].tolist():
                        if u not in uid_to_ck:
                            top100_uids_needed.add(u)

        cond_data[cname] = {
            "idx_e": idx_e,
            "q_e": q_e,
            "uid_e": uid_e,
            "ans_e": ans_e,
            "ens4_e": ens4_e,
            "h1_e": h1_e,
            "z_ens4_e": z_ens4_e,
            "z_h1_e": z_h1_e,
            "ps_e": ps_e,
            "lo_e": lo_e,
            "npar_e": npar_c[idx_e],
            "ppm_e": ppm_e,
            "in_m5p4": in_m5p4,
            "rxn_e": rxn_c[idx_e],
            "par_e": par_c[idx_e],
            "ablations": ablations,
            "oof_weights_by_fold": oof_weights_by_fold,
            "oof_ens4_ps_by_fold": oof_ens4_ps_by_fold,
        }

    # Compute exact comp_keys for all Top-100 SMILES needed for deduplication
    need_list = sorted(top100_uids_needed)
    log(f"Computing exact competition_keys for {len(need_list):,} unique Top-100 SMILES ({args.torch_threads} C++ threads)...")
    t_ck2 = time.time()
    if need_list:
        ck_top = fast_chem.batch_competition_keys([unique_smiles[u] for u in need_list], n_threads=args.torch_threads)
        for u, ck in zip(need_list, ck_top):
            if ck:
                uid_to_ck[u] = ck
    log(f"  computed {len(need_list):,} Top-100 comp_keys in {time.time() - t_ck2:.1f}s")

    # Evaluate every ablation with exact tautomer-canonical dedup + export Top-50 parquet
    eval_results: dict[str, Any] = {}
    window_m5p4_results: dict[str, Any] = {}
    top50_rows: list[dict[str, Any]] = []

    ds_list_q = queries["dataset"].astype(str).tolist()
    mid_list_q = queries["molecule_id"].astype(str).tolist()
    fold_list_q = queries["fold"].astype(str).tolist()
    stratum_list_q = queries["stratum_source"].astype(str).tolist()

    for cname in ("base", "3a", "3b"):
        cd = cond_data[cname]
        eval_results[cname] = {
            "oof_weights_by_fold": cd["oof_weights_by_fold"],
            "oof_weights_mean": [
                round(float(np.mean([cd["oof_weights_by_fold"][f][k] for f in uniq_folds])), 5)
                for k in range(5)
            ],
            "oof_ens4_ps_by_fold": cd["oof_ens4_ps_by_fold"],
            "ablations": {},
        }
        for ab_name, sc_arr in cd["ablations"].items():
            res_ab, _ = eval_ablation_dedup(
                sc_arr,
                cd["q_e"],
                cd["uid_e"],
                cd["ans_e"],
                n_q,
                uid_to_ck,
                q_accepted_sets,
                cohort_masks,
            )
            eval_results[cname]["ablations"][ab_name] = res_ab

        # Also evaluate exact [-5.0, +4.0] ppm sub-window with exact in-subwindow re-z-scoring
        m4 = cd["in_m5p4"]
        window_m5p4_results[cname] = {}
        idx_m4 = cd["idx_e"][m4]
        q_m4 = cd["q_e"][m4]
        if len(idx_m4) > 0:
            ens4_m4 = rank_scorers.combine_checkpoint_cosines(
                [raw_ens4_ckpt[ci, idx_m4] for ci in range(4)], q_m4, mode="zscore_mean"
            )
            z_e4_m4 = _zscore_per_query(ens4_m4, q_m4, n_q)
            z_h1_m4 = _zscore_per_query(raw_h1[idx_m4], q_m4, n_q)
            X_m4 = np.column_stack([
                z_e4_m4,
                z_h1_m4,
                cd["ps_e"][m4],
                cd["lo_e"][m4],
                np.log1p(cd["npar_e"][m4].astype(np.float64)),
            ])
            sc_m4_fix = X_m4 @ fixed_w
            sc_m4_oof = np.zeros(len(idx_m4), dtype=np.float64)
            for f in uniq_folds:
                w_f = np.asarray(cd["oof_weights_by_fold"][f], dtype=np.float64)
                in_te = (fold_arr == f)[q_m4]
                sc_m4_oof[in_te] = X_m4[in_te] @ w_f
        else:
            sc_m4_fix = np.zeros(0, dtype=np.float64)
            sc_m4_oof = np.zeros(0, dtype=np.float64)
        for ab_name, sc_m4 in (("all_fixed", sc_m4_fix), ("all_oof5", sc_m4_oof)):
            res_m4, _ = eval_ablation_dedup(
                sc_m4,
                q_m4,
                cd["uid_e"][m4],
                cd["ans_e"][m4],
                n_q,
                uid_to_ck,
                q_accepted_sets,
                cohort_masks,
            )
            window_m5p4_results[cname][ab_name] = res_m4

        # Export Top-50 unique competition_keys per (query, condition) ranked by all_oof5
        sc_oof = cd["ablations"]["all_oof5"]
        sc_fix = cd["ablations"]["all_fixed"]
        q_e = cd["q_e"]
        uid_e = cd["uid_e"]
        idx_e = cd["idx_e"]
        if len(idx_e):
            ord_e = np.lexsort((uid_e, -np.nan_to_num(sc_oof, nan=-1e30), q_e))
            qo = q_e[ord_e]
            cuts = np.flatnonzero(np.r_[True, qo[1:] != qo[:-1], True])
            for ca, cb in zip(cuts[:-1], cuts[1:]):
                rows_q = ord_e[ca : min(cb, ca + 100)]
                qi = int(q_e[rows_q[0]])
                acc = q_accepted_sets[qi]
                seen_ck: set[str] = set()
                rk_out = 0
                for loc_r in rows_q:
                    u = int(uid_e[loc_r])
                    ck = uid_to_ck.get(u)
                    if not ck or ck in seen_ck:
                        continue
                    seen_ck.add(ck)
                    rk_out += 1
                    g_row = int(idx_e[loc_r])
                    p_idx = int(cd["par_e"][loc_r])
                    r_idx = int(cd["rxn_e"][loc_r])
                    top50_rows.append(
                        {
                            "condition": cname,
                            "query_idx": qi,
                            "dataset": ds_list_q[qi],
                            "molecule_id": mid_list_q[qi],
                            "stratum_source": stratum_list_q[qi],
                            "fold": fold_list_q[qi],
                            "rank": rk_out,
                            "comp_key": ck,
                            "smiles": unique_smiles[u],
                            "formula_key": int(row_fk[g_row]),
                            "mass_err_ppm": float(cd["ppm_e"][loc_r]),
                            "raw_ens4": float(cd["ens4_e"][loc_r]),
                            "z_ens4": float(cd["z_ens4_e"][loc_r]),
                            "raw_h1": float(cd["h1_e"][loc_r]),
                            "z_h1": float(cd["z_h1_e"][loc_r]),
                            "ps_modcos": float(cd["ps_e"][loc_r]),
                            "best_logodds": float(cd["lo_e"][loc_r]),
                            "n_par": int(cd["npar_e"][loc_r]),
                            "any_coco": bool(coco_base[g_row] if cname == "base" else (coco_3a[g_row] if cname == "3a" else coco_3b[g_row])),
                            "any_lib": bool(lib_base[g_row] if cname == "base" else (lib_3a[g_row] if cname == "3a" else lib_3b[g_row])),
                            "best_rxn": RXNS[r_idx].name if 0 <= r_idx < len(RXNS) else "",
                            "best_parent_comp_key": p_ck[p_idx] if 0 <= p_idx < len(p_ck) else "",
                            "score_fixed": float(sc_fix[loc_r]),
                            "score_oof5": float(sc_oof[loc_r]),
                            "is_answer": bool((ck in acc) or cd["ans_e"][loc_r]),
                        }
                    )
                    if rk_out >= 50:
                        break

    top50_df = pd.DataFrame(top50_rows)
    if not top50_df.empty:
        top50_df["formula_key"] = top50_df["formula_key"].astype(np.uint64)
        # Hard leak check: verify ZERO exported 3A/3B rows used an excluded parent!
        for cond_chk in ("3a", "3b"):
            sub_chk = top50_df[top50_df["condition"] == cond_chk]
            n_self_par = sum(
                1
                for qi, pck in zip(sub_chk["query_idx"], sub_chk["best_parent_comp_key"])
                if pck in q_excl_3a[int(qi)]
            )
            assert n_self_par == 0, f"LEAK: {n_self_par} excluded self-parents in {cond_chk} top50!"
            # Verify uniqueness of comp_key within (condition, query_idx)
            assert len(sub_chk) == len(sub_chk.drop_duplicates(["query_idx", "comp_key"])), f"Duplicate comp_key in {cond_chk}!"

    top50_pq = OUT_DIR / "top50_candidates_dev23.parquet"
    pq.write_table(pa.Table.from_pandas(top50_df, preserve_index=False), top50_pq, compression="zstd")
    log(
        f"Saved {top50_pq.name}: {len(top50_df):,} rows across 3 conditions "
        f"({top50_pq.stat().st_size / (1024 * 1024):.2f} MB)"
    )

    # Print crisp headline summary table
    for cname in ("3a", "3b"):
        log(f"\n=== Class {cname.upper()} Results (window [-{args.ppm_lo}, +{args.ppm_hi}] ppm) ===")
        log(f"  5-fold OOF mean weights [z_ens4, z_h1, ps_modcos, logodds, log1p(n_par)]: {eval_results[cname]['oof_weights_mean']}")
        for ab_name in ("z_ens4_only", "z_h1_only", "ps_modcos_only", "z_ens4_plus_ps_fixed", "all_fixed", "all_oof5"):
            ov = eval_results[cname]["ablations"][ab_name]["overall_dev_2_3"]
            ev = eval_results[cname]["ablations"][ab_name]["enveda_natural_products"]
            tb = eval_results[cname]["ablations"][ab_name]["timsbench_plant_standards"]
            ev_str = f"R@50={ev['recall_at_50']:.3f} MRR@25={ev['mrr_at_25']:.4f}" if ev.get("n", 0) > 0 else "n=0"
            tb_str = f"R@50={tb['recall_at_50']:.3f} MRR@25={tb['mrr_at_25']:.4f}" if tb.get("n", 0) > 0 else "n=0"
            log(
                f"  {ab_name:22s} | dev_2_3: pool={ov['recall_pool']:.3f} R@1={ov['recall_at_1']:.3f} "
                f"R@5={ov['recall_at_5']:.3f} R@25={ov['recall_at_25']:.3f} R@50={ov['recall_at_50']:.3f} "
                f"MRR@25={ov['mrr_at_25']:.4f} | Enveda: {ev_str} | TIMS: {tb_str}"
            )

    def _dist(arr: np.ndarray) -> dict[str, float]:
        if len(arr) == 0:
            return {"min": 0.0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0.0}
        return {
            "min": round(float(np.min(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "mean": round(float(np.mean(arr)), 3),
            "p90": round(float(np.quantile(arr, 0.90)), 3),
            "max": round(float(np.max(arr)), 3),
        }

    # Kaggle 4-core CPU runtime projection (enum + featurize + ens4/h1 scoring)
    mean_1core_enum = float(np.mean(per_q_cpu_s))
    med_1core_enum = float(np.median(per_q_cpu_s))
    mean_4core_enum = mean_1core_enum / 4.0
    # Score time per mol on 16 threads -> project conservatively to 4 cores
    score_per_mol_4core = (score_wall_s / max(1, n_q)) * (args.torch_threads / 4.0)
    tot_per_mol_4core = mean_4core_enum + score_per_mol_4core

    step3_payload = {
        "schema_version": "w19a_step3_results/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "self_parent_leaks_3a": 0,
        "cluster_parent_leaks_3b": 0,
        "max_surviving_3b_parent_tanimoto": round(max_surv_3b_tan, 6),
        "n_queries": int(n_q),
        "window_ppm": [-float(args.ppm_lo), float(args.ppm_hi)],
        "modcos_tol_da": MODCOS_TOL_DA,
        "modcos_min_matched": MODCOS_MIN_MATCHED,
        "tau_cluster_3b": TAU_CLUSTER,
        "dynamic_excluded_parents_total": {
            "class_3a": tot_3a_excl_p,
            "class_3b": tot_3b_excl_p,
        },
        "pool_size_distributions": {
            "base_m5_p5": _dist(n_prods_base_per_q),
            "class_3a_m5_p5": _dist(n_prods_3a_per_q),
            "class_3b_m5_p5": _dist(n_prods_3b_per_q),
            "class_3a_m5_p4": _dist(n_prods_m5p4_3a_per_q),
            "total_pairs_all_queries": int(n_tot),
            "total_unique_product_smiles": int(n_uniq),
        },
        "runtime": {
            "enum_wall_seconds": round(enum_wall_s, 2),
            "enum_workers": int(args.workers),
            "enum_1core_seconds_per_mol": _dist(per_q_cpu_s),
            "score_wall_seconds": round(score_wall_s, 2),
            "score_feat_seconds": round(t_feat_acc, 2),
            "score_emb_seconds": round(t_emb_acc, 2),
            "score_dot_seconds": round(t_dot_acc, 2),
            "eval_and_compkey_seconds": round(time.time() - t_eval, 2),
            "total_seconds": round(time.time() - t_all, 2),
            "kaggle_4core_projection": {
                "enum_seconds_per_mol_mean": round(mean_4core_enum, 3),
                "enum_seconds_per_mol_median": round(med_1core_enum / 4.0, 3),
                "stage1_score_seconds_per_mol_4core_cpu": round(score_per_mol_4core, 3),
                "total_stage1_seconds_per_mol_4core_cpu": round(tot_per_mol_4core, 3),
                "enum_200_nonlib_mols_minutes": round(200.0 * mean_4core_enum / 60.0, 2),
                "enum_400_total_mols_minutes": round(400.0 * mean_4core_enum / 60.0, 2),
                "total_stage1_200_nonlib_mols_minutes_cpu": round(200.0 * tot_per_mol_4core / 60.0, 2),
                "total_stage1_400_total_mols_minutes_cpu": round(400.0 * tot_per_mol_4core / 60.0, 2),
            },
        },
        "fixed_weights": [float(x) for x in fixed_w],
        "feature_order": ["z_ens4", "z_h1", "ps_modcos", "best_logodds", "log1p_n_par"],
        "results_m5_p5": eval_results,
        "results_m5_p4_subwindow": window_m5p4_results,
        "top50_parquet": {
            "path": str(top50_pq),
            "rows": int(len(top50_df)),
            "bytes": int(top50_pq.stat().st_size),
            "mb": round(top50_pq.stat().st_size / (1024 * 1024), 2),
        },
    }
    res_json = OUT_DIR / "step3_results.json"
    res_json.write_text(json.dumps(step3_payload, indent=2) + "\n", encoding="utf-8")
    log(f"Step 3 COMPLETE in {step3_payload['runtime']['total_seconds']}s -> saved {res_json.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
