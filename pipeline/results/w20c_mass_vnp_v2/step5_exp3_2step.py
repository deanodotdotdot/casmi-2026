#!/usr/bin/env python3
"""Step 5 (W20C): Expansion 3 — Exact-Mass 2-Step High-Yield Biochemical Cascades
(Targeted Inverse-Delta) benchmarked on `boardsim_ac dev_2_3` (`n = 1,175`, 0 CU).

Uses the empirically discovered COCONUT->COCONUT 2-step cascades from `cascades_2step.json`
(zero eval reads!) and compares strictly bounded parent-pruning modes:
  - `new20_lib30`:        Top-20 strict-new (non-1-step) Δ_12, library parents with `ps_modcos >= 0.30`
  - `new20_lib20`:        Top-20 strict-new Δ_12, library parents with `ps_modcos >= 0.20`
  - `new35_lib30`:        Top-35 strict-new Δ_12, library parents with `ps_modcos >= 0.30`
  - `new20_lib30_coco`:   Top-20 strict-new Δ_12, Lib `ps_modcos >= 0.30` + top-K `ens4`-screened COCONUT parents
  - `new35_lib20_coco`:   Top-35 strict-new Δ_12, Lib `ps_modcos >= 0.20` + top-K `ens4`-screened COCONUT parents
  - `new20_ms_lib30_coco`: Diagnostic adding 4 multi-site 2-step pairs on existing 1-step deltas (`±2xCH2`, `±(OH+CH2)`)

Zero-leakage guarantees:
  - 0 CASMI reads, 0 `sealed_1_3` reads, 0 `final_slice_t1.txt` overlap.
  - Strict dynamic Class 3A (self-exclusion) and Class 3B (`T < 0.72` parent & library exclusion)
    enforced BEFORE top-K parent pruning so no excluded parent can leak or crowd out valid parents.
  - Measures rescues specifically on W19A's UNSOLVED MISSES across all 4 cohorts (Enveda, TIMS Bench,
    GNPS-COCO, GNPS-NP-Analog) plus full standalone & merged-with-W19A Stage-1 MRR@25 lift!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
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

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C

OUT_DIR = C.OUT_DIR
RES_DIR = Path(__file__).resolve().parent

# Bitflags for clean multi-variant tracking in a single pass
BIT_NEW20 = 1 << 0
BIT_NEW35 = 1 << 1
BIT_MULTISITE = 1 << 2
BIT_LIB30 = 1 << 3
BIT_LIB20 = 1 << 4
BIT_COCO = 1 << 5

# 4 classic multi-site 2-step pairs whose combined formula delta coincides with a 1-step delta
# (only evaluated in diagnostic `new20_ms_lib30_coco`; excluded from strict-new sets!)
MULTISITE_DIAG_CASCADES: list[dict[str, Any]] = [
    {
        "delta": [2, 4, 0, 0, 0, 0, 0, 0, 0, 0],
        "delta_str": "C+2H+4_2xCH2",
        "logodds": 0.25,
        "pairs": [
            ("o_methylation", "o_methylation", 0.25),
            ("o_methylation", "n_methylation", 0.0),
            ("o_methylation", "c_methylation_arom", 0.0),
            ("o_methylation", "ester_methylation", 0.5),
        ],
    },
    {
        "delta": [-2, -4, 0, 0, 0, 0, 0, 0, 0, 0],
        "delta_str": "C-2H-4_2xdeCH2",
        "logodds": 3.50,
        "pairs": [
            ("o_demethylation", "o_demethylation", 3.50),
            ("c_demethylation_aliph", "c_demethylation_aliph", 3.50),
            ("o_demethylation", "c_demethylation_aliph", 3.20),
            ("o_demethylation", "n_demethylation_aliph", 2.80),
        ],
    },
    {
        "delta": [1, 2, 0, 1, 0, 0, 0, 0, 0, 0],
        "delta_str": "C+1H+2O+1_OH_CH2",
        "logodds": 0.15,
        "pairs": [
            ("hydroxylation_arom", "o_methylation", 0.15),
            ("hydroxylation_aliph", "o_methylation", 0.0),
            ("o_methylation", "hydroxylation_arom", 0.15),
        ],
    },
    {
        "delta": [-1, -2, 0, -1, 0, 0, 0, 0, 0, 0],
        "delta_str": "C-1H-2O-1_deOH_deCH2",
        "logodds": 2.40,
        "pairs": [
            ("o_demethylation", "dehydroxylation_arom", 2.40),
            ("o_demethylation", "dehydroxylation_aliph", 2.20),
            ("c_demethylation_aliph", "dehydroxylation_aliph", 2.20),
        ],
    },
]

_SH: dict[str, Any] = {}


def _load_cascade_specs(cascades_json: Path) -> list[dict[str, Any]]:
    data = json.loads(cascades_json.read_text(encoding="utf-8"))
    top35 = data["all_ranked_top50"][:35]
    specs: list[dict[str, Any]] = []
    for idx, item in enumerate(top35):
        d_tup = tuple(int(x) for x in item["delta"])
        assert d_tup not in set(VNG.UNIQUE_DELTAS), f"Strict-new 2-step delta {d_tup} is in 1-step!"
        # Keep top 4 distinct reaction pairs per combined delta (high yield, bounded branching)
        pairs: list[tuple[str, str, float]] = []
        for pr in item["top_pairs"][:4]:
            pairs.append((str(pr["r1"]), str(pr["r2"]), float(pr["logodds"])))
        if not pairs:
            continue
        group_bit = BIT_NEW35 | (BIT_NEW20 if idx < 20 else 0)
        specs.append(
            {
                "cid": len(specs),
                "delta": np.asarray(d_tup, dtype=np.int64),
                "delta_mass": float(np.asarray(d_tup, dtype=np.float64) @ rules.MASSES),
                "delta_str": str(item["delta_str"]),
                "logodds": float(item["logodds"]),
                "group_bit": group_bit,
                "pairs": pairs,
            }
        )
    for ms in MULTISITE_DIAG_CASCADES:
        d_arr = np.asarray(ms["delta"], dtype=np.int64)
        specs.append(
            {
                "cid": len(specs),
                "delta": d_arr,
                "delta_mass": float(d_arr.astype(np.float64) @ rules.MASSES),
                "delta_str": str(ms["delta_str"]),
                "logodds": float(ms["logodds"]),
                "group_bit": BIT_MULTISITE,
                "pairs": list(ms["pairs"]),
            }
        )
    return specs


def _screen_lib_and_collect_coco_worker(qi: int) -> dict[str, Any]:
    """Phase A per query:
    1. Binary-search all 2-step deltas in `clean_parents` (`±5 ppm`).
    2. Compute dynamic 3A/3B eligibility (`excl_3a`, `T < 0.72`).
    3. For library parents: compute Numba `ps_modcos(qi, p)` and keep top-K_lib with `ps_modcos >= 0.20`
       separately for 3A and 3B.
    4. For COCONUT parents: collect `(cid, pidx, ok_3b)` candidates for batched `ens4` parent pre-screening.
    """
    from rdkit import DataStructs, RDLogger

    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    sh = _SH
    mq = float(sh["q_blind_mass"][qi])
    dm_lo = mq * float(sh["ppm_lo"]) * 1e-6
    dm_hi = mq * float(sh["ppm_hi"]) * 1e-6
    excl_3a: frozenset[str] = sh["q_excl_3a"][qi]
    q_fp = BAD.morgan2048_fp(sh["q_true_smiles"][qi])
    assert q_fp is not None

    p_mass: np.ndarray = sh["p_mass"]
    p_fk: np.ndarray = sh["p_fk"]
    p_ck: list[str] = sh["p_ck"]
    p_ik: list[str] = sh["p_ik"]
    p_smi: list[str] = sh["p_smi"]
    p_coco: np.ndarray = sh["p_coco"]
    p_lib_kidx: np.ndarray = sh["p_lib_kidx"]
    q_cons = sh["q_cons"]
    l_cons = sh["l_cons"]
    cascades = sh["cascades"]
    k_lib = int(sh["k_lib_per_delta"])
    min_ps_lib = float(sh["min_ps_lib"])

    elig_cache: dict[int, tuple[bool, bool]] = {}
    ps_cache: dict[int, float] = {}
    max_surv_3b = 0.0

    # Selected library parent tasks: (cid, pidx, ps_val, ok_3b)
    lib_selected_3a: list[tuple[int, int, float, bool]] = []
    lib_selected_3b: list[tuple[int, int, float]] = []
    # In-window COCONUT parents needing ens4 pre-screening: (cid, pidx, ok_3b)
    coco_in_win: list[tuple[int, int, bool]] = []

    for c in cascades:
        cid = int(c["cid"])
        dm = float(c["delta_mass"])
        d_vec = c["delta"]
        lo = mq - dm - dm_lo
        hi = mq - dm + dm_hi
        if hi <= 0.0:
            continue
        i0 = int(np.searchsorted(p_mass, lo, side="left"))
        i1 = int(np.searchsorted(p_mass, hi, side="right"))
        if i1 <= i0:
            continue

        lib_cands_3a: list[tuple[float, int, bool]] = []
        lib_cands_3b: list[tuple[float, int]] = []

        for pidx in range(i0, i1):
            lk = int(p_lib_kidx[pidx])
            is_coco = bool(p_coco[pidx])
            if lk < 0 and not is_coco:
                continue

            # Fast formula validity check before any RDKit FP
            pc = rules.unpack_keys([int(p_fk[pidx])])[0]
            tc = pc + d_vec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            if not rules.valid(tc.reshape(1, -1))[0]:
                continue

            # If library parent, check fast Numba ps_modcos BEFORE computing Morgan FP when non-COCONUT!
            ps_val = 0.0
            if lk >= 0:
                ps_cached = ps_cache.get(pidx)
                if ps_cached is None:
                    ps_cached = C.ps_modcos_query_vs_lib(qi, lk, q_cons, l_cons)
                    ps_cache[pidx] = ps_cached
                ps_val = ps_cached
                if ps_val < min_ps_lib and not is_coco:
                    continue

            elig = elig_cache.get(pidx)
            if elig is None:
                ok_3a = (p_ck[pidx] not in excl_3a) and (p_ik[pidx] not in excl_3a)
                if not ok_3a:
                    ok_3b = False
                else:
                    pfp = BAD.morgan2048_fp(p_smi[pidx])
                    if pfp is None:
                        ok_3b = False
                    else:
                        sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp))
                        ok_3b = sim_t < C.TAU_CLUSTER
                        if ok_3b and sim_t > max_surv_3b:
                            max_surv_3b = sim_t
                elig = (ok_3a, ok_3b)
                elig_cache[pidx] = elig
            ok_3a, ok_3b = elig
            if not ok_3a:
                continue

            if lk >= 0 and ps_val >= min_ps_lib:
                lib_cands_3a.append((ps_val, pidx, ok_3b))
                if ok_3b:
                    lib_cands_3b.append((ps_val, pidx))
            if is_coco:
                coco_in_win.append((cid, pidx, ok_3b))

        if lib_cands_3a:
            lib_cands_3a.sort(key=lambda x: (-x[0], x[1]))
            for ps_v, pidx, ok3b in lib_cands_3a[:k_lib]:
                lib_selected_3a.append((cid, pidx, ps_v, ok3b))
        if lib_cands_3b:
            lib_cands_3b.sort(key=lambda x: (-x[0], x[1]))
            for ps_v, pidx in lib_cands_3b[:k_lib]:
                lib_selected_3b.append((cid, pidx, ps_v))

    return {
        "qi": qi,
        "seconds": time.perf_counter() - t0,
        "max_surv_3b": max_surv_3b,
        "lib_selected_3a": lib_selected_3a,
        "lib_selected_3b": lib_selected_3b,
        "coco_in_win": coco_in_win,
    }


def _apply_2step_cascade(
    pmol: Any,
    pc: np.ndarray,
    r1_name: str,
    r2_name: str,
    target_counts: np.ndarray,
    *,
    max_step1: int = 6,
    max_step2: int = 5,
    max_total: int = 16,
) -> list[str]:
    from rdkit import Chem

    r1 = VNG.REACTIONS_BY_NAME[r1_name]
    r2 = VNG.REACTIONS_BY_NAME[r2_name]
    c1 = pc + np.asarray(r1.delta, dtype=np.int64)
    if (c1 < 0).any() or (c1 > rules.KEY_MAX).any():
        return []
    if not rules.valid(c1.reshape(1, -1))[0]:
        return []
    prods1 = VNG.apply_reaction_to_mol(pmol, r1, c1, max_products=max_step1)
    if not prods1:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for s1 in prods1:
        m1 = Chem.MolFromSmiles(s1)
        if m1 is None:
            continue
        prods2 = VNG.apply_reaction_to_mol(m1, r2, target_counts, max_products=max_step2)
        for s2 in prods2:
            if s2 not in seen:
                seen.add(s2)
                out.append(s2)
                if len(out) >= max_total:
                    return out
    return out


def _enumerate_2step_worker(task: tuple[int, list[tuple[int, int, float, int, bool, bool]]]) -> dict[str, Any]:
    """Phase C per query: execute 2-step SMIRKS on pruned parent tasks.

    Each task entry is `(cid, pidx, ps_val, src_bits, ok_3a, ok_3b)`.
    """
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    qi, ptasks = task
    sh = _SH
    mq = float(sh["q_blind_mass"][qi])
    p_mass: np.ndarray = sh["p_mass"]
    p_fk: np.ndarray = sh["p_fk"]
    p_smi: list[str] = sh["p_smi"]
    cascades = sh["cascades"]

    mol_cache: dict[int, Any] = {}
    cnt_cache: dict[int, np.ndarray] = {}

    # Aggregated per product SMILES:
    # [0:fk, 1:ppm, 2:par_3a_set, 3:par_3b_set, 4:ps_3a, 5:ps_3b, 6:lo_3a, 7:lo_3b,
    #  8:flags_3a, 9:flags_3b,
    #  10:par_lib30_new20_3a, 11:par_lib30_new20_3b,
    #  12:par_lib20_new20_3a, 13:par_lib20_new20_3b,
    #  14:par_lib30_new35_3a, 15:par_lib30_new35_3b]
    agg: dict[str, list[Any]] = {}
    t_lib30_acc = 0.0
    t_coco_acc = 0.0

    for cid, pidx, ps_val, src_bits, ok_3a, ok_3b in ptasks:
        tp0 = time.perf_counter()
        c = cascades[cid]
        d_vec = c["delta"]
        dm = float(c["delta_mass"])
        grp_bit = int(c["group_bit"])
        full_bits = grp_bit | src_bits

        pmol = mol_cache.get(pidx)
        if pmol is None and pidx not in mol_cache:
            pmol = VNG._prepare_parent_mol(p_smi[pidx])
            mol_cache[pidx] = pmol
        if pmol is None:
            continue
        pc = cnt_cache.get(pidx)
        if pc is None:
            pc = rules.unpack_keys([int(p_fk[pidx])])[0]
            cnt_cache[pidx] = pc
        tc = pc + d_vec
        tc_key = int(rules.pack_keys(tc.reshape(1, -1))[0])
        prod_ppm = (float(p_mass[pidx]) + dm - mq) / mq * 1e6

        is_lib30_n20 = bool((src_bits & BIT_LIB30) and (grp_bit & BIT_NEW20))
        is_lib20_n20 = bool((src_bits & BIT_LIB20) and (grp_bit & BIT_NEW20))
        is_lib30_n35 = bool((src_bits & BIT_LIB30) and (grp_bit & BIT_NEW35))

        for r1_name, r2_name, lo_val in c["pairs"]:
            prods = _apply_2step_cascade(pmol, pc, r1_name, r2_name, tc)
            if not prods:
                continue
            for smi_out in prods:
                rec = agg.get(smi_out)
                if rec is None:
                    rec = [
                        tc_key,
                        prod_ppm,
                        set(),
                        set(),
                        0.0,
                        0.0,
                        -10.0,
                        -10.0,
                        0,
                        0,
                        set(),
                        set(),
                        set(),
                        set(),
                        set(),
                        set(),
                    ]
                    agg[smi_out] = rec
                if ok_3a:
                    rec[2].add(pidx)
                    if ps_val > rec[4]:
                        rec[4] = ps_val
                    if lo_val > rec[6]:
                        rec[6] = lo_val
                    rec[8] |= full_bits
                    if is_lib30_n20:
                        rec[10].add(pidx)
                    if is_lib20_n20:
                        rec[12].add(pidx)
                    if is_lib30_n35:
                        rec[14].add(pidx)
                if ok_3b:
                    rec[3].add(pidx)
                    if ps_val > rec[5]:
                        rec[5] = ps_val
                    if lo_val > rec[7]:
                        rec[7] = lo_val
                    rec[9] |= full_bits
                    if is_lib30_n20:
                        rec[11].add(pidx)
                    if is_lib20_n20:
                        rec[13].add(pidx)
                    if is_lib30_n35:
                        rec[15].add(pidx)

        dt = time.perf_counter() - tp0
        if src_bits & BIT_LIB30:
            t_lib30_acc += dt
        if src_bits & BIT_COCO:
            t_coco_acc += dt

    n_c = len(agg)
    smis_out = list(agg.keys())
    fk_out = np.empty(n_c, dtype=np.uint64)
    ppm_out = np.empty(n_c, dtype=np.float32)
    npar_3a = np.empty(n_c, dtype=np.int16)
    npar_3b = np.empty(n_c, dtype=np.int16)
    ps_3a = np.empty(n_c, dtype=np.float32)
    ps_3b = np.empty(n_c, dtype=np.float32)
    lo_3a = np.empty(n_c, dtype=np.float32)
    lo_3b = np.empty(n_c, dtype=np.float32)
    flags_3a = np.empty(n_c, dtype=np.uint16)
    flags_3b = np.empty(n_c, dtype=np.uint16)

    for j, s in enumerate(smis_out):
        r = agg[s]
        fk_out[j] = r[0]
        ppm_out[j] = r[1]
        npar_3a[j] = min(32767, len(r[2]))
        npar_3b[j] = min(32767, len(r[3]))
        ps_3a[j] = r[4]
        ps_3b[j] = r[5]
        lo_3a[j] = r[6] if r[2] else -10.0
        lo_3b[j] = r[7] if r[3] else -10.0
        flags_3a[j] = r[8]
        flags_3b[j] = r[9]

    return {
        "qi": qi,
        "seconds": time.perf_counter() - t0,
        "seconds_lib30": t_lib30_acc,
        "seconds_coco": t_coco_acc,
        "smiles": smis_out,
        "fk": fk_out,
        "ppm": ppm_out,
        "npar_3a": npar_3a,
        "npar_3b": npar_3b,
        "ps_3a": ps_3a,
        "ps_3b": ps_3b,
        "lo_3a": lo_3a,
        "lo_3b": lo_3b,
        "flags_3a": flags_3a,
        "flags_3b": flags_3b,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--torch-threads", type=int, default=14)
    ap.add_argument("--ppm-lo", type=float, default=5.0)
    ap.add_argument("--ppm-hi", type=float, default=5.0)
    ap.add_argument("--k-lib-per-delta", type=int, default=12)
    ap.add_argument("--k-coco-per-delta", type=int, default=3)
    ap.add_argument("--k-coco-max-per-query", type=int, default=20)
    ap.add_argument("--min-ps-lib", type=float, default=0.20)
    args = ap.parse_args()

    t_all = time.time()
    C.warmup_numba()
    bundle = C.load_dev23_bundle(OUT_DIR)
    queries = bundle["queries"]
    n_q = bundle["n_q"]
    q_accepted_sets = bundle["q_accepted_sets"]
    q_true_fks = bundle["q_true_fks"]
    fold_arr = bundle["fold_arr"]
    cohort_masks = bundle["cohort_masks"]

    cascades = _load_cascade_specs(OUT_DIR / "cascades_2step.json")
    C.log(f"Loaded {len(cascades)} 2-step cascades (35 strict-new + {len(MULTISITE_DIAG_CASCADES)} multi-site diag)")

    # Load clean W19A parents (693,218 clean COCONUT + lib parents)
    parents = pq.read_table(C.W19A_INPUT_DIR / "clean_parents.parquet").to_pandas()
    prot_keys = bundle["prot_keys"]
    assert int(parents["comp_key"].isin(prot_keys).sum()) == 0
    assert int(parents["ik14"].isin(prot_keys).sum()) == 0

    p_ck = parents["comp_key"].astype(str).tolist()
    p_ik = parents["ik14"].astype(str).tolist()
    p_smi = parents["smiles"].astype(str).tolist()
    p_mass = parents["exact_mass"].to_numpy(dtype=np.float64)
    p_fk = parents["formula_key"].to_numpy(dtype=np.uint64)
    p_coco = parents["in_coconut"].to_numpy(dtype=bool)
    lib_map = bundle["lib_ck_to_idx"]
    p_lib_kidx = np.array([lib_map.get(ck, -1) for ck in p_ck], dtype=np.int32)

    # Phase A: Screen library parents by ps_modcos and collect in-window COCONUT parents
    global _SH
    _SH = {
        "q_blind_mass": queries["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_excl_3a": bundle["q_excl_3a"],
        "q_true_smiles": queries["primary_smiles"].astype(str).tolist(),
        "ppm_lo": float(args.ppm_lo),
        "ppm_hi": float(args.ppm_hi),
        "p_mass": p_mass,
        "p_fk": p_fk,
        "p_ck": p_ck,
        "p_ik": p_ik,
        "p_smi": p_smi,
        "p_coco": p_coco,
        "p_lib_kidx": p_lib_kidx,
        "q_cons": bundle["q_cons"],
        "l_cons": bundle["l_cons"],
        "cascades": cascades,
        "k_lib_per_delta": int(args.k_lib_per_delta),
        "min_ps_lib": float(args.min_ps_lib),
    }

    t_scr = time.time()
    C.log(f"Phase A: Screening library parents (`ps_modcos >= {args.min_ps_lib}`) & collecting in-window COCONUT parents...")
    scr_res: list[dict[str, Any] | None] = [None] * n_q
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for r in ex.map(_screen_lib_and_collect_coco_worker, range(n_q), chunksize=8):
            scr_res[int(r["qi"])] = r
    screen_s = time.time() - t_scr
    max_surv_3b = float(max(r["max_surv_3b"] for r in scr_res))
    assert max_surv_3b < C.TAU_CLUSTER, f"LEAK: surviving 3B parent T={max_surv_3b}"

    n_lib_tasks_3a = sum(len(r["lib_selected_3a"]) for r in scr_res)
    n_coco_win = sum(len(r["coco_in_win"]) for r in scr_res)
    C.log(
        f"Phase A done in {screen_s:.1f}s | lib selected (3A)={n_lib_tasks_3a:,} ({n_lib_tasks_3a/n_q:.1f}/mol) | "
        f"COCONUT in-window pairs={n_coco_win:,} ({n_coco_win/n_q:.1f}/mol)"
    )

    # Phase B: Fast batched `ens4` pre-screening of unique in-window COCONUT parents
    t_prescr = time.time()
    # Collect unique (qi, pidx) pairs across all in-window COCONUT entries
    qp_pairs: set[tuple[int, int]] = set()
    for r in scr_res:
        qi = int(r["qi"])
        for _cid, pidx, _ok3b in r["coco_in_win"]:
            qp_pairs.add((qi, int(pidx)))
    qp_list = sorted(qp_pairs)
    coco_pidx_list = sorted({pidx for _qi, pidx in qp_list})
    pidx_to_u = {pidx: i for i, pidx in enumerate(coco_pidx_list)}
    c_row_q = np.array([qi for qi, _p in qp_list], dtype=np.int32)
    c_row_u = np.array([pidx_to_u[p] for _qi, p in qp_list], dtype=np.int32)
    coco_smis = [p_smi[p] for p in coco_pidx_list]
    C.log(f"Phase B: Pre-screening {len(qp_list):,} (query, COCONUT parent) pairs ({len(coco_smis):,} unique parents) with ens4...")
    c_e4_ckpt, _c_h1, c_sc_t = C.score_candidates_ens4_h1(
        coco_smis, c_row_q, c_row_u, bundle["ens4"], bundle["q_h1_logits"], torch_threads=args.torch_threads
    )
    c_ens4 = rank_scorers.combine_checkpoint_cosines(
        [c_e4_ckpt[ci].astype(np.float64) for ci in range(4)], c_row_q, mode="zscore_mean"
    )
    qp_to_score: dict[tuple[int, int], float] = {
        (int(qi), int(pidx)): float(sc) for (qi, pidx), sc in zip(qp_list, c_ens4.tolist())
    }
    prescr_s = time.time() - t_prescr
    C.log(f"Phase B done in {prescr_s:.1f}s")

    # Assemble per-query pruned parent tasks combining Lib (`ps >= 0.20`/`0.30`) + top-K `ens4` COCONUT
    enum_tasks: list[tuple[int, list[tuple[int, int, float, int, bool, bool]]]] = []
    tot_coco_sel_3a = 0
    for qi in range(n_q):
        r = scr_res[qi]
        # Map (cid, pidx) -> [ps_val, src_bits, ok_3a, ok_3b]
        merged_t: dict[tuple[int, int], list[Any]] = {}

        for cid, pidx, ps_v, ok3b in r["lib_selected_3a"]:
            sb = BIT_LIB20 | (BIT_LIB30 if ps_v >= 0.30 else 0)
            k = (cid, pidx)
            if k not in merged_t:
                merged_t[k] = [ps_v, sb, True, ok3b]
            else:
                merged_t[k][0] = max(merged_t[k][0], ps_v)
                merged_t[k][1] |= sb
                merged_t[k][2] = True
                merged_t[k][3] = merged_t[k][3] or ok3b

        for cid, pidx, ps_v in r["lib_selected_3b"]:
            sb = BIT_LIB20 | (BIT_LIB30 if ps_v >= 0.30 else 0)
            k = (cid, pidx)
            if k not in merged_t:
                merged_t[k] = [ps_v, sb, True, True]
            else:
                merged_t[k][0] = max(merged_t[k][0], ps_v)
                merged_t[k][1] |= sb
                merged_t[k][3] = True

        # Select top K_coco_per_delta per cascade AND cap at K_coco_max_per_query globally (separately for 3A & 3B)
        by_cid_3a: dict[int, list[tuple[float, int, bool]]] = defaultdict(list)
        by_cid_3b: dict[int, list[tuple[float, int]]] = defaultdict(list)
        for cid, pidx, ok3b in r["coco_in_win"]:
            sc = qp_to_score.get((qi, int(pidx)), -1e9)
            if not np.isfinite(sc):
                continue
            by_cid_3a[cid].append((sc, int(pidx), bool(ok3b)))
            if ok3b:
                by_cid_3b[cid].append((sc, int(pidx)))

        top_c_3a: list[tuple[float, int, int, bool]] = []
        for cid, lst in by_cid_3a.items():
            lst.sort(key=lambda x: (-x[0], x[1]))
            for sc, pidx, ok3b in lst[: args.k_coco_per_delta]:
                top_c_3a.append((sc, cid, pidx, ok3b))
        top_c_3a.sort(key=lambda x: (-x[0], x[1], x[2]))
        for _sc, cid, pidx, ok3b in top_c_3a[: args.k_coco_max_per_query]:
            tot_coco_sel_3a += 1
            k = (cid, pidx)
            if k not in merged_t:
                merged_t[k] = [0.0, BIT_COCO, True, ok3b]
            else:
                merged_t[k][1] |= BIT_COCO
                merged_t[k][2] = True
                merged_t[k][3] = merged_t[k][3] or ok3b

        top_c_3b: list[tuple[float, int, int]] = []
        for cid, lst in by_cid_3b.items():
            lst.sort(key=lambda x: (-x[0], x[1]))
            for sc, pidx in lst[: args.k_coco_per_delta]:
                top_c_3b.append((sc, cid, pidx))
        top_c_3b.sort(key=lambda x: (-x[0], x[1], x[2]))
        for _sc, cid, pidx in top_c_3b[: args.k_coco_max_per_query]:
            k = (cid, pidx)
            if k not in merged_t:
                merged_t[k] = [0.0, BIT_COCO, True, True]
            else:
                merged_t[k][1] |= BIT_COCO
                merged_t[k][3] = True

        ptasks = [(cid, pidx, float(v[0]), int(v[1]), bool(v[2]), bool(v[3])) for (cid, pidx), v in merged_t.items()]
        enum_tasks.append((qi, ptasks))

    C.log(f"Phase C: Executing 2-step SMIRKS across {n_q:,} queries (COCONUT selected 3A={tot_coco_sel_3a:,}, {tot_coco_sel_3a/n_q:.1f}/mol)...")
    t_enum = time.time()
    q_results: list[dict[str, Any] | None] = [None] * n_q
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for res in ex.map(_enumerate_2step_worker, enum_tasks, chunksize=8):
            q_results[int(res["qi"])] = res
    enum_wall_s = time.time() - t_enum
    _SH.clear()

    per_q_s = np.array([r["seconds"] for r in q_results], dtype=np.float64)
    per_q_s_lib30 = np.array([r["seconds_lib30"] for r in q_results], dtype=np.float64)
    per_q_s_coco = np.array([r["seconds_coco"] for r in q_results], dtype=np.float64)

    # Flatten rows & deduplicate SMILES
    n_tot = int(sum(len(r["smiles"]) for r in q_results))
    smi_to_uid: dict[str, int] = {}
    unique_smiles: list[str] = []
    row_q = np.empty(n_tot, dtype=np.int32)
    row_uid = np.empty(n_tot, dtype=np.int32)
    row_fk = np.empty(n_tot, dtype=np.uint64)
    row_ppm = np.empty(n_tot, dtype=np.float32)
    npar_3a = np.empty(n_tot, dtype=np.int16)
    npar_3b = np.empty(n_tot, dtype=np.int16)
    ps_3a = np.empty(n_tot, dtype=np.float32)
    ps_3b = np.empty(n_tot, dtype=np.float32)
    lo_3a = np.empty(n_tot, dtype=np.float32)
    lo_3b = np.empty(n_tot, dtype=np.float32)
    flags_3a = np.empty(n_tot, dtype=np.uint16)
    flags_3b = np.empty(n_tot, dtype=np.uint16)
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
        npar_3a[sl] = r["npar_3a"]
        npar_3b[sl] = r["npar_3b"]
        ps_3a[sl] = r["ps_3a"]
        ps_3b[sl] = r["ps_3b"]
        lo_3a[sl] = r["lo_3a"]
        lo_3b[sl] = r["lo_3b"]
        flags_3a[sl] = r["flags_3a"]
        flags_3b[sl] = r["flags_3b"]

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
    C.log(
        f"Phase C done in {enum_wall_s:.1f}s wall (1-core mean={per_q_s.mean():.3f}s/mol, lib30={per_q_s_lib30.mean():.3f}s, coco={per_q_s_coco.mean():.3f}s) | "
        f"{n_tot:,} pairs -> {n_uniq:,} unique SMILES"
    )

    # Phase D: Stage-1 ens4 + W13-C1 H1 scoring of all 2-step products
    raw_ens4_ckpt, raw_h1, score_timing = C.score_candidates_ens4_h1(
        unique_smiles, row_q, row_uid, bundle["ens4"], bundle["q_h1_logits"], torch_threads=args.torch_threads
    )

    uid_to_ck: dict[int, str] = {}
    tfk_uids = sorted(set(row_uid[cand_matches_true_fk].tolist()))
    C.log(f"Computing exact comp_keys for {len(tfk_uids):,} true-formula 2-step unique SMILES...")
    C.compute_comp_keys_for_uids(tfk_uids, unique_smiles, uid_to_ck, n_threads=args.torch_threads)
    is_ans_all = np.zeros(n_tot, dtype=bool)
    for r in np.flatnonzero(cand_matches_true_fk).tolist():
        ck = uid_to_ck.get(int(row_uid[r]))
        if ck is not None and ck in q_accepted_sets[int(row_q[r])]:
            is_ans_all[r] = True
    C.log(f"Exact 2-step raw pool answer matches: {int(is_ans_all.sum()):,} rows across {len(np.unique(row_q[is_ans_all]))} queries")

    # Save compact scored pool for exact Step 6 fusion with W19A!
    pq.write_table(
        pa.Table.from_pydict({"uid": np.arange(n_uniq, dtype=np.int32), "smiles": unique_smiles}),
        OUT_DIR / "exp3_unique_smiles.parquet",
        compression="zstd",
    )
    np.savez_compressed(
        OUT_DIR / "exp3_2step_scored_pool.npz",
        row_q=row_q,
        row_uid=row_uid,
        row_fk=row_fk,
        row_ppm=row_ppm,
        npar_3a=npar_3a,
        npar_3b=npar_3b,
        ps_3a=ps_3a,
        ps_3b=ps_3b,
        lo_3a=lo_3a,
        lo_3b=lo_3b,
        flags_3a=flags_3a,
        flags_3b=flags_3b,
        raw_ens4_ckpt=raw_ens4_ckpt,
        raw_h1=raw_h1,
        is_ans_all=is_ans_all,
    )

    # Load W19A unsolved miss masks from Step 4 (if present) for dedicated miss-rescue breakdown!
    w19a_ph = {"3a": np.zeros(n_q, dtype=bool), "3b": np.zeros(n_q, dtype=bool)}
    w19a_r25 = {"3a": np.zeros(n_q, dtype=bool), "3b": np.zeros(n_q, dtype=bool)}
    exp2_eval_npz = OUT_DIR / "exp2_per_query_eval.npz"
    has_w19a_masks = exp2_eval_npz.is_file()
    if has_w19a_masks:
        with np.load(exp2_eval_npz, allow_pickle=False) as z2:
            w19a_ph["3a"] = z2["w19a_3a_ph"].copy()
            w19a_ph["3b"] = z2["w19a_3b_ph"].copy()
            w19a_r25["3a"] = (z2["w19a_3a_fr"] >= 1) & (z2["w19a_3a_fr"] <= 25)
            w19a_r25["3b"] = (z2["w19a_3b_fr"] >= 1) & (z2["w19a_3b_fr"] <= 25)

    # Evaluate all 6 Expansion-3 variants standalone + miss rescue diagnostics
    def _variant_mask(fl: np.ndarray, npc: np.ndarray, vname: str) -> np.ndarray:
        ok = npc > 0
        if vname == "new20_lib30":
            return ok & ((fl & BIT_NEW20) != 0) & ((fl & BIT_LIB30) != 0)
        if vname == "new20_lib20":
            return ok & ((fl & BIT_NEW20) != 0) & ((fl & BIT_LIB20) != 0)
        if vname == "new35_lib30":
            return ok & ((fl & BIT_NEW35) != 0) & ((fl & BIT_LIB30) != 0)
        if vname == "new20_lib30_coco":
            return ok & ((fl & BIT_NEW20) != 0) & (((fl & BIT_LIB30) != 0) | ((fl & BIT_COCO) != 0))
        if vname == "new35_lib20_coco":
            return ok & ((fl & BIT_NEW35) != 0) & (((fl & BIT_LIB20) != 0) | ((fl & BIT_COCO) != 0))
        if vname == "new20_ms_lib30_coco":
            return ok & (((fl & BIT_NEW20) != 0) | ((fl & BIT_MULTISITE) != 0)) & (((fl & BIT_LIB30) != 0) | ((fl & BIT_COCO) != 0))
        raise ValueError(vname)

    vnames = (
        "new20_lib30",
        "new20_lib20",
        "new35_lib30",
        "new20_lib30_coco",
        "new35_lib20_coco",
        "new20_ms_lib30_coco",
    )

    prep: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float], np.ndarray]] = {}
    top_uids_needed: set[int] = set()
    for cond in ("3a", "3b"):
        npc = npar_3a if cond == "3a" else npar_3b
        psc = ps_3a if cond == "3a" else ps_3b
        loc = lo_3a if cond == "3a" else lo_3b
        flc = flags_3a if cond == "3a" else flags_3b
        for vname in vnames:
            m = _variant_mask(flc, npc, vname)
            idx = np.flatnonzero(m)
            q_e, u_e, a_e = row_q[idx], row_uid[idx], is_ans_all[idx]
            cnt_per_q = np.bincount(q_e, minlength=n_q) if len(q_e) else np.zeros(n_q, dtype=np.int64)
            if len(idx) > 0:
                ens4_e = rank_scorers.combine_checkpoint_cosines(
                    [raw_ens4_ckpt[ci, idx].astype(np.float64) for ci in range(4)], q_e, mode="zscore_mean"
                )
                z_e4 = C.zscore_per_query(ens4_e, q_e, n_q)
                z_h1 = C.zscore_per_query(raw_h1[idx].astype(np.float64), q_e, n_q)
                X = np.column_stack([z_e4, z_h1, psc[idx].astype(np.float64), loc[idx].astype(np.float64), np.log1p(npc[idx].astype(np.float64))])
                sc_oof, _wf, w_mean = C.fit_5fold_oof_scores(X, a_e, q_e, fold_arr, init_w=(1.0, 0.5, 2.0, 0.25, 0.6))
                top_uids_needed |= C.collect_top_uids(sc_oof, q_e, u_e, top_k=100)
            else:
                sc_oof = np.zeros(0, dtype=np.float64)
                w_mean = [0.0] * 5
            prep[(cond, vname)] = (sc_oof, q_e, u_e, a_e, w_mean, cnt_per_q)

    C.compute_comp_keys_for_uids(sorted(top_uids_needed), unique_smiles, uid_to_ck, n_threads=args.torch_threads)
    ck_uids = sorted(uid_to_ck.keys())
    pq.write_table(
        pa.Table.from_pydict({"uid": np.array(ck_uids, dtype=np.int32), "comp_key": [uid_to_ck[u] for u in ck_uids]}),
        OUT_DIR / "exp3_uid_compkeys.parquet",
        compression="zstd",
    )

    results: dict[str, Any] = {"3a": {}, "3b": {}}
    for cond in ("3a", "3b"):
        C.log(f"\n=== EXPANSION 3 (Targeted 2-Step Cascades, Standalone) — Class {cond.upper()} ===")
        for vname in vnames:
            sc_oof, q_e, u_e, a_e, w_mean, cnt_per_q = prep[(cond, vname)]
            metrics, rr25, fr, ph = C.eval_stage1_dedup(
                sc_oof, q_e, u_e, a_e, n_q, uid_to_ck, q_accepted_sets, cohort_masks
            )
            miss_rescues: dict[str, Any] = {}
            if has_w19a_masks:
                miss_pool_m = ~w19a_ph[cond]
                miss_r25_m = ~w19a_r25[cond]
                r25_hit = (fr >= 1) & (fr <= 25)
                r50_hit = (fr >= 1) & (fr <= 50)
                for cname, cmask in cohort_masks.items():
                    mp = cmask & miss_pool_m
                    mr = cmask & miss_r25_m
                    miss_rescues[cname] = {
                        "n_w19a_pool_misses": int(mp.sum()),
                        "rescued_into_pool": int((mp & ph).sum()),
                        "rescued_into_top25_from_pool_miss": int((mp & r25_hit).sum()),
                        "rescued_into_top50_from_pool_miss": int((mp & r50_hit).sum()),
                        "n_w19a_r25_misses": int(mr.sum()),
                        "rescued_into_top25_from_r25_miss": int((mr & r25_hit).sum()),
                    }
            results[cond][vname] = {
                "cands_per_mol": C.dist_summary(cnt_per_q),
                "oof_weights_mean": w_mean,
                "cohorts": metrics,
                "w19a_unsolved_miss_rescues": miss_rescues,
            }
            ov = metrics["overall_dev_2_3"]
            ev = metrics["enveda_natural_products"]
            tb = metrics["timsbench_plant_standards"]
            gc = metrics["gnps_timstof_coconut"]
            ga = metrics["gnps_timstof_np_analog"]
            mr_str = ""
            if has_w19a_masks:
                mo = miss_rescues["overall_dev_2_3"]
                mev = miss_rescues["enveda_natural_products"]
                mgc = miss_rescues["gnps_timstof_coconut"]
                mga = miss_rescues["gnps_timstof_np_analog"]
                mr_str = (
                    f" | NEW vs w19a-miss(pool->R25): ALL={mo['rescued_into_pool']}->{mo['rescued_into_top25_from_pool_miss']} "
                    f"(Ev={mev['rescued_into_pool']}, COCO={mgc['rescued_into_pool']}, Analog={mga['rescued_into_pool']})"
                )
            C.log(
                f"  {vname:20s} | cands/mol={cnt_per_q.mean():6.1f} | ALL: pool={ov['recall_pool']:.3f} R25={ov['recall_at_25']:.3f} MRR={ov['mrr_at_25']:.4f} | "
                f"Ev={ev['mrr_at_25']:.4f} TB={tb['mrr_at_25']:.4f} COCO={gc['mrr_at_25']:.4f} Analog={ga['mrr_at_25']:.4f}{mr_str}"
            )

    payload = {
        "schema_version": "w20c_exp3_2step/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "max_surviving_3b_parent_tanimoto": round(max_surv_3b, 6),
        "n_queries": int(n_q),
        "k_lib_per_delta": int(args.k_lib_per_delta),
        "k_coco_per_delta": int(args.k_coco_per_delta),
        "k_coco_max_per_query": int(args.k_coco_max_per_query),
        "min_ps_lib": float(args.min_ps_lib),
        "runtime": {
            "phase_a_screen_s": round(screen_s, 2),
            "phase_b_coco_ens4_prescreen_s": round(prescr_s, 2),
            "phase_c_2step_enum_wall_s": round(enum_wall_s, 2),
            "phase_c_1core_all_s": C.dist_summary(per_q_s),
            "phase_c_1core_lib30_s": C.dist_summary(per_q_s_lib30),
            "phase_c_1core_coco_s": C.dist_summary(per_q_s_coco),
            **score_timing,
            "total_seconds": round(time.time() - t_all, 2),
        },
        "total_pairs_all": int(n_tot),
        "total_unique_smiles_all": int(n_uniq),
        "results": results,
    }
    out_json = RES_DIR / "exp3_2step_report.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    C.log(f"Saved {out_json} in {payload['runtime']['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
