#!/usr/bin/env python3
"""Wave 26B Step 2B-v2 — High-Reach Deduplicated 2-Step MITM (Mechanism 1 Neural Tier-0/1 + Mechanism 2 LibAll).

Fixes ALL 4 reach bottlenecks diagnosed in Step 2B v1 (100% strictly unsupervised catalog, 0 eval reads,
0 Tier-2 parents, 0 CASMI, 0 sealed_1_3, 0 final_slice_t1):
  1. Unordered Commuting-Pair Deduplication: collapses duplicate `(A, B)` / `(B, A)` pairs into ONE
     higher-logodds-first (or empirically directional) ordered pair, expanding to up to `8` DISTINCT
     pairs per delta (`18` surgical `(remove_X, add_X)` pairs for `0(ISO)`!).
  2. Unleashed Mechanism 2 (`M2_LibAll` on `268k` measured-MS2 library parents):
     - `PPM_LIB = 13.5 ppm` around `M_q_corr = M_q / (1 + 1.45e-6)`,
     - `MAX_LIB_TASKS_PER_Q = 120`, `allpairs_min_lo_sum = -3.0` (plus all symmetric self-pairs `lo >= -3.5`),
     - Branching cap `STEP1 = 8, STEP2 = 6, TOTAL = 20`.
  3. Supercharged Mechanism 1 (`M1_NeuralTier01` on ALL `1.11M` clean Tier-0/1 parents):
     - Top-`200` strictly unsupervised `step1c` deltas (INCLUDING `ZERO_ISO`, `IN_1STEP`, `NEW`),
     - `PPM_NEURAL = 8.5 ppm` around `M_q_corr` (tagging `abs_ppm_corr` so `<=6.0` vs `<=8.5` slices cleanly),
     - Per-delta diversity cap `MAX_NEURAL_PER_DELTA = 10`, total `MAX_NEURAL_TASKS_PER_Q = 160`
       (tagging exact `nrk = 1..160` for instant slicing `M ∈ {30, 50, 80, 120, 160}`!),
     - Branching cap `STEP1 = 6, STEP2 = 5, TOTAL = 16`.
  4. Saves the exact unsupervised `mitm_v2_catalog.json` (~0.35 MiB) for exact production reuse!

Outputs (in `build/w26b_c3_2step_mitm_reach/`):
  - `mitm_v2_catalog.json`
  - `arm_2step_mitm_v2_pool.npz` + `arm_2step_mitm_v2_smiles.parquet`
  - `pipeline/results/w26b_c3_2step_mitm_reach/step2b_v2_mitm_stage0_report.json`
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
from rdkit import Chem, DataStructs, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.paths import INPUTS, OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C

W24B_ASSETS = INPUTS / "w24b_u2_tier01_rxns"
W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
OUT_DIR = OUT / "w26b_c3_2step_mitm_reach"
RES_DIR = Path(__file__).resolve().parent

TIMSTOF_PPM_OFFSET = 1.45
PPM_LIB = 13.5
PPM_NEURAL = 8.5
MAX_LIB_TASKS_PER_Q = 120
MAX_NEURAL_PER_DELTA = 10
MAX_NEURAL_TASKS_PER_Q = 160

# Bitflags
BIT_M2_LIB20 = 1 << 0
BIT_M2_LIB25 = 1 << 1
BIT_M2_ALLPAIRS = 1 << 2
BIT_M1_NEURAL = 1 << 3
BIT_ZERO_ISO = 1 << 4
BIT_IN_1STEP = 1 << 5
BIT_NEW_DELTA = 1 << 6
BIT_TIER1 = 1 << 7


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_dedup_2step_specs(
    assets: dict[str, Any],
    step1c_path: Path,
    *,
    top_k_neural_deltas: int = 200,
    max_pairs_per_delta_lib: int = 8,
    max_pairs_per_delta_neu: int = 6,
    allpairs_min_lo_sum: float = -3.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate commuting `{r1, r2}` unordered pairs strictly unsupervised from `step1c` + `rxn_logodds`!"""
    rxns: list[VNG.Reaction] = assets["u2_rxns"]
    rxn_lo: np.ndarray = assets["u2_rxn_logodds"]
    rname_to_idx = {r.name: i for i, r in enumerate(rxns)}
    one_step_deltas = {r.delta for r in rxns}
    zero_delta = tuple([0] * len(rules.ELEMENTS))

    raw1c = json.loads(step1c_path.read_text(encoding="utf-8"))
    step1c_specs: list[dict[str, Any]] = []
    seen_deltas: set[tuple[int, ...]] = set()

    for rank_idx, item in enumerate(raw1c["ranked_deltas"]):
        d_tup = tuple(int(x) for x in item["delta"])
        dtype = str(item["delta_type"])
        raw_pairs = item.get("top_pairs", [])

        # Group by unordered set {i1, i2} to collapse commuting duplicates!
        by_unord: dict[tuple[int, int], list[tuple[int, int, int, float]]] = defaultdict(list)
        for pr in raw_pairs:
            i1 = rname_to_idx.get(str(pr["r1"]))
            i2 = rname_to_idx.get(str(pr["r2"]))
            if i1 is None or i2 is None:
                continue
            uk = (min(i1, i2), max(i1, i2))
            by_unord[uk].append((int(i1), int(i2), int(pr["n_coco_hits"]), float(pr["logodds"])))

        dedup_scored: list[tuple[int, float, int, int, float]] = []
        for uk, entries in by_unord.items():
            # Sort entries by hits desc, then higher first-step logodds (removal first!)
            entries.sort(key=lambda e: (-e[2], -float(rxn_lo[e[0]]), -e[3]))
            best_e = entries[0]
            if len(entries) == 2:
                e0, e1 = entries[0], entries[1]
                # If both orders are comparable (commuting: e1 hits >= 35% of e0 hits), pick higher-logodds FIRST!
                if e1[2] >= 0.35 * e0[2]:
                    chosen = e0 if float(rxn_lo[e0[0]]) >= float(rxn_lo[e1[0]]) else e1
                else:
                    chosen = e0  # strongly directional (e.g. hydroxylation -> dehydrogenation_co)
                tot_hits = e0[2] + e1[2]
                best_lo = max(e0[3], e1[3])
                dedup_scored.append((tot_hits, best_lo, chosen[0], chosen[1], chosen[3]))
            else:
                dedup_scored.append((best_e[2], best_e[3], best_e[0], best_e[1], best_e[3]))

        dedup_scored.sort(key=lambda x: (-x[0], -x[1]))
        cap = 16 if dtype == "ZERO_ISO" else max_pairs_per_delta_lib
        pairs: list[tuple[int, int, float]] = []
        seen_unord: set[tuple[int, int]] = set()
        for _h, _blo, i1, i2, lo in dedup_scored[:cap]:
            pairs.append((i1, i2, float(lo)))
            seen_unord.add((min(i1, i2), max(i1, i2)))

        # For ZERO_ISO, guarantee surgical (remove_X, add_X) regioisomer shifts are present (unsupervised!)
        if dtype == "ZERO_ISO":
            for r1n, r2n in (
                ("o_demethylation", "o_methylation"),
                ("c_demethylation_arom", "c_methylation_arom"),
                ("n_demethylation_aliph", "n_methylation"),
                ("dehydroxylation_arom", "hydroxylation_arom"),
                ("dehydroxylation_aliph", "hydroxylation_aliph"),
                ("demethoxylation_arom", "methoxylation_arom"),
                ("o_deacetylation", "o_acetylation"),
                ("o_deglycosylation_hex", "o_hexosylation"),
                ("o_dedeoxyhexosylation", "o_deoxyhexosylation"),
                ("o_depentosylation_pyr", "o_pentosylation"),
                ("o_degalloylation", "o_galloylation"),
                ("o_debenzoylation", "o_benzoylation"),
                ("deprenylation", "c_prenylation_arom"),
                ("o_desulfation", "o_sulfation"),
                ("dechlorination_arom", "chlorination_arom"),
                ("dehydration", "hydration_cc"),
            ):
                i1, i2 = rname_to_idx.get(r1n), rname_to_idx.get(r2n)
                if i1 is not None and i2 is not None and (min(i1, i2), max(i1, i2)) not in seen_unord:
                    seen_unord.add((min(i1, i2), max(i1, i2)))
                    pairs.append((int(i1), int(i2), float(rxn_lo[i1] + rxn_lo[i2])))

        if not pairs:
            continue
        seen_deltas.add(d_tup)
        d_arr = np.asarray(d_tup, dtype=np.int64)
        step1c_specs.append({
            "cid": len(step1c_specs),
            "rank_1c": rank_idx + 1,
            "delta": d_arr,
            "delta_tup": d_tup,
            "delta_mass": float(d_arr.astype(np.float64) @ rules.MASSES),
            "delta_str": str(item["delta_str"]),
            "delta_type": dtype,
            "logodds": float(item["logodds"]),
            "pairs_lib": pairs,
            "pairs_neu": pairs[: (14 if dtype == "ZERO_ISO" else max_pairs_per_delta_neu)],
            "is_neural_active": (rank_idx < top_k_neural_deltas),
            "is_allpairs_extra": False,
        })

    # Extra ALL 109x109 high-lo pairs for Mechanism 2 (deduplicated unordered, removal first!)
    extra_by_delta: dict[tuple[int, ...], dict[tuple[int, int], tuple[float, int, int]]] = defaultdict(dict)
    n_r = len(rxns)
    for i1 in range(n_r):
        lo1 = float(rxn_lo[i1])
        d1 = rxns[i1].delta
        for i2 in range(i1, n_r):
            lo2 = float(rxn_lo[i2])
            is_sym_self = (i1 == i2) and (lo1 >= -3.5)
            if (not is_sym_self) and ((lo1 + lo2) < allpairs_min_lo_sum):
                continue
            d12 = tuple(int(a + b) for a, b in zip(d1, rxns[i2].delta))
            if d12 in seen_deltas:
                continue
            # Put higher-logodds step first!
            a_i, b_i = (i1, i2) if lo1 >= lo2 else (i2, i1)
            extra_by_delta[d12][(i1, i2)] = (lo1 + lo2, a_i, b_i)

    extra_specs: list[dict[str, Any]] = []
    for d12, pmap in sorted(extra_by_delta.items(), key=lambda kv: -max(x[0] for x in kv[1].values())):
        plist = sorted(pmap.values(), key=lambda x: (-x[0], x[1], x[2]))
        top_p = [(int(a_i), int(b_i), float(los)) for los, a_i, b_i in plist[:4]]
        d_arr = np.asarray(d12, dtype=np.int64)
        dtype = "ZERO_ISO" if d12 == zero_delta else ("IN_1STEP" if d12 in one_step_deltas else "NEW")
        extra_specs.append({
            "cid": len(step1c_specs) + len(extra_specs),
            "rank_1c": 9999,
            "delta": d_arr,
            "delta_tup": d12,
            "delta_mass": float(d_arr.astype(np.float64) @ rules.MASSES),
            "delta_str": "".join(f"{el}{c:+d}" for el, c in zip(rules.ELEMENTS, d12) if c != 0) or "0(ISO)",
            "delta_type": dtype,
            "logodds": float(top_p[0][2]),
            "pairs_lib": top_p,
            "pairs_neu": [],
            "is_neural_active": False,
            "is_allpairs_extra": True,
        })
    return step1c_specs, extra_specs


_G: dict[str, Any] = {}


def _phase_a_worker(qi: int) -> dict[str, Any]:
    g = _G
    mq_corr = float(g["q_mq"][qi]) / (1.0 + TIMSTOF_PPM_OFFSET * 1e-6)
    excl_3a: frozenset[str] = g["q_excl_3a"][qi]
    q_fp = BAD.morgan2048_fp(g["q_smi"][qi])
    assert q_fp is not None

    p_mass: np.ndarray = g["p_mass"]
    p_fk: np.ndarray = g["p_fk"]
    p_ck: list[str] = g["p_ck"]
    p_ik: list[str] = g["p_ik"]
    p_smi: list[str] = g["p_smi"]
    p_tier: np.ndarray = g["p_tier"]
    p_lib_kidx: np.ndarray = g["p_lib_kidx"]
    lib_pidx: np.ndarray = g["lib_pidx"]
    lib_mass: np.ndarray = g["lib_mass"]
    q_cons = g["q_cons"]
    l_cons = g["l_cons"]
    all_specs: list[dict[str, Any]] = g["all_specs"]

    elig_cache: dict[int, tuple[bool, bool, float]] = {}
    ps_cache: dict[int, float] = {}
    max_surv_3b = 0.0

    def get_elig(pi: int) -> tuple[bool, bool]:
        nonlocal max_surv_3b
        c = elig_cache.get(pi)
        if c is None:
            ok_3a = (p_ck[pi] not in excl_3a) and (p_ik[pi] not in excl_3a)
            if not ok_3a:
                c = (False, False, 1.0)
            else:
                pfp = BAD.morgan2048_fp(p_smi[pi])
                sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp)) if pfp is not None else 1.0
                ok_3b = sim_t < C.TAU_CLUSTER
                if ok_3b and sim_t > max_surv_3b:
                    max_surv_3b = sim_t
                c = (True, ok_3b, sim_t)
            elig_cache[pi] = c
        return c[0], c[1]

    def get_ps(pi: int) -> float:
        lk = int(p_lib_kidx[pi])
        if lk < 0:
            return 0.0
        v = ps_cache.get(lk, -1.0)
        if v < 0.0:
            v = C.ps_modcos_query_vs_lib(qi, lk, q_cons, l_cons)
            ps_cache[lk] = v
        return v

    # 1. Mechanism 2: Library-Anchored ALL-Pairs (`PPM_LIB = 13.5 ppm corr`, `MAX_LIB_TASKS_PER_Q = 120`)
    dm_lib = mq_corr * PPM_LIB * 1e-6
    lib_cands_3a: list[tuple[float, int, int, float]] = []
    lib_cands_3b: list[tuple[float, int, int, float]] = []

    for spec in all_specs:
        cid = int(spec["cid"])
        dm = float(spec["delta_mass"])
        dvec = spec["delta"]
        tp = mq_corr - dm
        if tp < 30.0:
            continue
        is_extra = bool(spec["is_allpairs_extra"])
        min_ps = 0.25 if is_extra else 0.20
        a = int(np.searchsorted(lib_mass, tp - dm_lib, side="left"))
        b = int(np.searchsorted(lib_mass, tp + dm_lib, side="right"))
        if b <= a:
            continue
        for pos in range(a, b):
            pi = int(lib_pidx[pos])
            ps_v = get_ps(pi)
            if ps_v < min_ps:
                continue
            pc = rules.unpack_keys(np.array([int(p_fk[pi])], dtype=np.uint64))[0].astype(np.int64)
            tc = pc + dvec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            if not rules.valid(tc.reshape(1, -1))[0]:
                continue
            ok_3a, ok_3b = get_elig(pi)
            if not ok_3a:
                continue
            ppm_err = abs(((float(p_mass[pi]) + dm) - mq_corr) / mq_corr * 1e6)
            # Prioritize high ps_modcos + mass accuracy + unsupervised delta logodds
            sk = ps_v + 0.08 * np.exp(-0.5 * (ppm_err / 4.0) ** 2) + 0.02 * max(-2.0, min(4.0, float(spec["logodds"])))
            lib_cands_3a.append((sk, cid, pi, ps_v))
            if ok_3b:
                lib_cands_3b.append((sk, cid, pi, ps_v))

    lib_cands_3a.sort(key=lambda x: (-x[0], x[1], x[2]))
    lib_cands_3b.sort(key=lambda x: (-x[0], x[1], x[2]))
    lib_sel_3a = [(cid, pi, ps_v) for _, cid, pi, ps_v in lib_cands_3a[:MAX_LIB_TASKS_PER_Q]]
    lib_sel_3b = [(cid, pi, ps_v) for _, cid, pi, ps_v in lib_cands_3b[:MAX_LIB_TASKS_PER_Q]]

    # 2. Mechanism 1: Exact-Mass Tier-0/1 Parent Collection across Top-200 step1c deltas (`PPM_NEURAL = 8.5 ppm`)
    dm_neu = mq_corr * PPM_NEURAL * 1e-6
    neural_in_win: list[tuple[int, int, bool, float, float]] = []  # (cid, pidx, ok_3b, ps_v, abs_ppm_corr)
    for spec in all_specs:
        if not spec["is_neural_active"]:
            continue
        cid = int(spec["cid"])
        dm = float(spec["delta_mass"])
        dvec = spec["delta"]
        tp = mq_corr - dm
        if tp < 30.0:
            continue
        a = int(np.searchsorted(p_mass, tp - dm_neu, side="left"))
        b = int(np.searchsorted(p_mass, tp + dm_neu, side="right"))
        if b <= a:
            continue
        for pi in range(a, b):
            if int(p_tier[pi]) > 1:
                continue
            pc = rules.unpack_keys(np.array([int(p_fk[pi])], dtype=np.uint64))[0].astype(np.int64)
            tc = pc + dvec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            if not rules.valid(tc.reshape(1, -1))[0]:
                continue
            ok_3a, ok_3b = get_elig(pi)
            if not ok_3a:
                continue
            ps_v = get_ps(pi) if int(p_tier[pi]) == 0 else 0.0
            abs_ppm = abs(((float(p_mass[pi]) + dm) - mq_corr) / mq_corr * 1e6)
            neural_in_win.append((cid, pi, ok_3b, ps_v, abs_ppm))

    return {
        "qi": qi,
        "max_surv_3b": max_surv_3b,
        "lib_sel_3a": lib_sel_3a,
        "lib_sel_3b": lib_sel_3b,
        "neural_in_win": neural_in_win,
    }


def _apply_2step_u2(
    pmol: Any,
    pc: np.ndarray,
    r1: VNG.Reaction,
    r2: VNG.Reaction,
    tc: np.ndarray,
    s1_max: int,
    s2_max: int,
    tot_max: int,
) -> list[str]:
    c1 = pc + np.asarray(r1.delta, dtype=np.int64)
    if (c1 < 0).any() or (c1 > rules.KEY_MAX).any():
        return []
    if not rules.valid(c1.reshape(1, -1))[0]:
        return []
    prods1 = VNG.apply_reaction_to_mol(pmol, r1, c1, max_products=s1_max)
    if not prods1:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for s1 in prods1:
        m1 = Chem.MolFromSmiles(s1)
        if m1 is None:
            continue
        prods2 = VNG.apply_reaction_to_mol(m1, r2, tc, max_products=s2_max)
        for s2 in prods2:
            if s2 not in seen:
                seen.add(s2)
                out.append(s2)
                if len(out) >= tot_max:
                    return out
    return out


def _phase_c_worker(
    task: tuple[int, list[tuple[int, int, float, float, int, int]], list[tuple[int, int, float, float, int, int]]]
) -> dict[str, Any]:
    qi, tasks_3a, tasks_3b = task
    g = _G
    mq_corr = float(g["q_mq"][qi]) / (1.0 + TIMSTOF_PPM_OFFSET * 1e-6)
    p_mass: np.ndarray = g["p_mass"]
    p_fk: np.ndarray = g["p_fk"]
    p_ck: list[str] = g["p_ck"]
    p_smi: list[str] = g["p_smi"]
    p_tier: np.ndarray = g["p_tier"]
    all_specs: list[dict[str, Any]] = g["all_specs"]
    rxns: list[VNG.Reaction] = g["rxns"]

    mol_cache: dict[int, Any] = {}
    cnt_cache: dict[int, np.ndarray] = {}

    def run_list(tlist: list[tuple[int, int, float, float, int, int]]) -> list[tuple[Any, ...]]:
        agg: dict[str, list[Any]] = {}
        for cid, pidx, ps_val, par_neu, src_fl, n_rk in tlist:
            spec = all_specs[cid]
            dvec = spec["delta"]
            dm = float(spec["delta_mass"])
            rank_1c = int(spec["rank_1c"])
            dt_flag = (
                BIT_ZERO_ISO if spec["delta_type"] == "ZERO_ISO"
                else (BIT_IN_1STEP if spec["delta_type"] == "IN_1STEP" else BIT_NEW_DELTA)
            )
            t1_flag = BIT_TIER1 if int(p_tier[pidx]) == 1 else 0
            fl = int(src_fl) | dt_flag | t1_flag
            is_lib_task = (src_fl & (BIT_M2_LIB20 | BIT_M2_ALLPAIRS)) != 0
            pairs_use = spec["pairs_lib"] if is_lib_task else spec["pairs_neu"]
            s1_m, s2_m, tot_m = (8, 6, 20) if is_lib_task else (6, 5, 16)

            if pidx not in mol_cache:
                mol_cache[pidx] = VNG._prepare_parent_mol(p_smi[pidx])
            pmol = mol_cache[pidx]
            if pmol is None:
                continue
            pc = cnt_cache.get(pidx)
            if pc is None:
                pc = rules.unpack_keys(np.array([int(p_fk[pidx])], dtype=np.uint64))[0].astype(np.int64)
                cnt_cache[pidx] = pc
            tc = pc + dvec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            tfk = int(rules.pack_keys(tc[None, :])[0])
            ppm_c = float(((float(p_mass[pidx]) + dm) - mq_corr) / mq_corr * 1e6)
            abs_ppm = abs(ppm_c)
            pck = p_ck[pidx]

            for r1_i, r2_i, lo_v in pairs_use:
                prods = _apply_2step_u2(pmol, pc, rxns[r1_i], rxns[r2_i], tc, s1_m, s2_m, tot_m)
                if not prods:
                    continue
                for s_out in prods:
                    if s_out == p_smi[pidx]:
                        continue
                    rec = agg.get(s_out)
                    if rec is None:
                        agg[s_out] = [
                            tfk, abs_ppm, ppm_c, {pck}, float(ps_val), float(lo_v), float(par_neu),
                            fl, rank_1c, n_rk if n_rk > 0 else 9999,
                        ]
                    else:
                        if abs_ppm < rec[1]:
                            rec[1] = abs_ppm
                            rec[2] = ppm_c
                        rec[3].add(pck)
                        if ps_val > rec[4]:
                            rec[4] = float(ps_val)
                        if lo_v > rec[5]:
                            rec[5] = float(lo_v)
                        if par_neu > rec[6]:
                            rec[6] = float(par_neu)
                        rec[7] |= fl
                        if rank_1c < rec[8]:
                            rec[8] = rank_1c
                        if 0 < n_rk < rec[9]:
                            rec[9] = n_rk
        return [
            (s, r[0], r[2], len(r[3]), r[4], r[5], r[6], r[7], r[8], r[9])
            for s, r in agg.items()
        ]

    return {
        "qi": qi,
        "rows_3a": run_list(tasks_3a),
        "rows_3b": run_list(tasks_3b),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--top-k-neural-deltas", type=int, default=200)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)

    bundle = C.load_dev23_bundle(W20C_BUILD)
    q_df = bundle["queries"]
    assets = MV.load_mass_vnp_assets(W24B_ASSETS, log=log)
    assert int(assets["n_tier2_parents"]) == 0
    C.warmup_numba()

    step1c_path = OUT_DIR / "step1c_unsupervised_2step_catalog.json"
    step1c_specs, extra_specs = build_dedup_2step_specs(
        assets, step1c_path, top_k_neural_deltas=args.top_k_neural_deltas
    )
    all_specs = step1c_specs + extra_specs
    log(
        f"Loaded {len(step1c_specs)} deduplicated step1c deltas (top {args.top_k_neural_deltas} neural) "
        f"+ {len(extra_specs)} deduplicated ALL-109x109 extra deltas = {len(all_specs)} total"
    )

    # Serialize clean unsupervised catalog JSON (strictly 0 eval reads!) for exact production reuse!
    rxns_list = assets["u2_rxns"]
    cat_out = {
        "schema_version": "w26b_mitm_v2_catalog/v1",
        "eval_reads": 0,
        "casmi_files_read": 0,
        "final_slice_t1_overlap": 0,
        "top_k_neural_deltas": args.top_k_neural_deltas,
        "step1c_deltas": [
            {
                "rank_1c": s["rank_1c"],
                "delta": [int(x) for x in s["delta_tup"]],
                "delta_str": s["delta_str"],
                "delta_type": s["delta_type"],
                "logodds": round(float(s["logodds"]), 6),
                "pairs_lib": [[rxns_list[a].name, rxns_list[b].name, round(lo, 4)] for a, b, lo in s["pairs_lib"]],
                "pairs_neu": [[rxns_list[a].name, rxns_list[b].name, round(lo, 4)] for a, b, lo in s["pairs_neu"]],
            }
            for s in step1c_specs
        ],
        "extra_lib_deltas": [
            {
                "delta": [int(x) for x in s["delta_tup"]],
                "delta_str": s["delta_str"],
                "delta_type": s["delta_type"],
                "logodds": round(float(s["logodds"]), 4),
                "pairs_lib": [[rxns_list[a].name, rxns_list[b].name, round(lo, 4)] for a, b, lo in s["pairs_lib"]],
            }
            for s in extra_specs
        ],
    }
    cat_p = OUT_DIR / "mitm_v2_catalog.json"
    cat_p.write_text(json.dumps(cat_out, separators=(",", ":")), encoding="utf-8")
    log(f"Saved production-ready unsupervised catalog -> {cat_p} ({cat_p.stat().st_size / 1024:.1f} KB)")

    lib_mask = (assets["p_tier"] == 0) & (assets["p_lib_kidx"] >= 0)
    lib_pidx = np.flatnonzero(lib_mask).astype(np.int32)
    lib_mass = assets["p_mass"][lib_pidx].copy()

    _G.clear()
    _G.update({
        "q_mq": q_df["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_smi": q_df["primary_smiles"].astype(str).tolist(),
        "q_excl_3a": bundle["q_excl_3a"],
        "p_mass": assets["p_mass"],
        "p_fk": assets["p_fk"],
        "p_ck": assets["p_ck"],
        "p_ik": assets["p_ik"],
        "p_smi": assets["p_smi"],
        "p_tier": assets["p_tier"],
        "p_lib_kidx": assets["p_lib_kidx"],
        "lib_pidx": lib_pidx,
        "lib_mass": lib_mass,
        "q_cons": bundle["q_cons"],
        "l_cons": bundle["l_cons"],
        "all_specs": all_specs,
        "rxns": rxns_list,
    })

    # Phase A
    tA = time.time()
    lib_3a_by_q: list[list[tuple[int, int, float]]] = [[] for _ in range(1175)]
    lib_3b_by_q: list[list[tuple[int, int, float]]] = [[] for _ in range(1175)]
    neu_win_by_q: list[list[tuple[int, int, bool, float, float]]] = [[] for _ in range(1175)]
    max_surv_3b = 0.0

    log("Phase A: Screening Mechanism 2 (LibAll ±13.5ppm) + collecting Mechanism 1 (Neural Top-200 ±8.5ppm)...")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for idx, res in enumerate(ex.map(_phase_a_worker, range(1175), chunksize=4), 1):
            qi = int(res["qi"])
            max_surv_3b = max(max_surv_3b, float(res["max_surv_3b"]))
            lib_3a_by_q[qi] = res["lib_sel_3a"]
            lib_3b_by_q[qi] = res["lib_sel_3b"]
            neu_win_by_q[qi] = res["neural_in_win"]
            if idx % 200 == 0 or idx == 1175:
                log(f"  Phase A {idx}/1175 ({time.time() - tA:.1f}s)")
    assert max_surv_3b < C.TAU_CLUSTER
    phase_a_s = time.time() - tA
    log(
        f"Phase A done in {phase_a_s:.1f}s | Lib3A={sum(len(x) for x in lib_3a_by_q):,} "
        f"Lib3B={sum(len(x) for x in lib_3b_by_q):,} | NeuralInWin={sum(len(x) for x in neu_win_by_q):,}"
    )

    # Phase B: Score unique (q, parent) pairs with ens4 + W13-C1 H1
    tB = time.time()
    qp_keys_list: list[int] = []
    for qi in range(1175):
        seen_p: set[int] = set()
        for _cid, pi, _ok3b, _ps, _ap in neu_win_by_q[qi]:
            if pi not in seen_p:
                seen_p.add(pi)
                qp_keys_list.append(qi * 10_000_000 + pi)
        for _cid, pi, _ps in lib_3a_by_q[qi]:
            if pi not in seen_p:
                seen_p.add(pi)
                qp_keys_list.append(qi * 10_000_000 + pi)
    qp_keys = np.unique(np.asarray(qp_keys_list, dtype=np.int64))
    qp_q = (qp_keys // 10_000_000).astype(np.int64)
    qp_p = (qp_keys % 10_000_000).astype(np.int64)
    uniq_p, inv_p = np.unique(qp_p, return_inverse=True)
    p_smi_all = assets["p_smi"]
    uniq_p_smis = [p_smi_all[int(pi)] for pi in uniq_p.tolist()]

    log(f"Phase B: Scoring {len(qp_keys):,} unique (q, parent) pairs ({len(uniq_p_smis):,} unique parents)...")
    par_e4, par_h1, par_meta = C.score_candidates_ens4_h1(
        uniq_p_smis, qp_q, inv_p.astype(np.int32), bundle["ens4"], bundle["q_h1_logits"],
        torch_threads=min(14, args.workers),
    )
    par_e4_comb = rank_scorers.combine_checkpoint_cosines(
        [par_e4[ci].astype(np.float64) for ci in range(4)], qp_q, mode="zscore_mean"
    )
    par_z_e4 = C.zscore_per_query(par_e4_comb, qp_q, 1175)
    par_z_h1 = C.zscore_per_query(par_h1.astype(np.float64), qp_q, 1175)
    par_neu_comb = par_z_e4 + 0.30 * par_z_h1
    phase_b_s = time.time() - tB
    log(f"Phase B done in {phase_b_s:.1f}s")

    def lookup_par_score(qi: int, pi: int) -> float:
        k = qi * 10_000_000 + pi
        pos = int(np.searchsorted(qp_keys, k))
        return float(par_neu_comb[pos]) if (pos < len(qp_keys) and qp_keys[pos] == k) else 0.0

    # Per-delta diversity cap (`MAX_NEURAL_PER_DELTA = 10`) + total cap `MAX_NEURAL_TASKS_PER_Q = 160`!
    spec_lo_clip = np.array([max(-2.0, min(4.0, float(sp["logodds"]))) for sp in all_specs], dtype=np.float64)
    phase_c_tasks = []

    def select_diverse_neural(scored: list[tuple[float, int, int, float, float]]) -> list[tuple[float, int, int, float, float]]:
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        cnt_d: dict[int, int] = defaultdict(int)
        out: list[tuple[float, int, int, float, float]] = []
        for item in scored:
            cid = item[1]
            if cnt_d[cid] >= MAX_NEURAL_PER_DELTA:
                continue
            cnt_d[cid] += 1
            out.append(item)
            if len(out) >= MAX_NEURAL_TASKS_PER_Q:
                break
        return out

    for qi in range(1175):
        n3a_s: list[tuple[float, int, int, float, float]] = []
        n3b_s: list[tuple[float, int, int, float, float]] = []
        for cid, pi, ok_3b, ps_v, abs_ppm in neu_win_by_q[qi]:
            pn = lookup_par_score(qi, pi)
            mg = float(np.exp(-0.5 * (abs_ppm / 3.5) ** 2))
            rk_sc = pn + 0.50 * mg + 0.15 * spec_lo_clip[cid] + 1.50 * ps_v
            n3a_s.append((rk_sc, cid, pi, ps_v, pn))
            if ok_3b:
                n3b_s.append((rk_sc, cid, pi, ps_v, pn))

        sel3a = select_diverse_neural(n3a_s)
        sel3b = select_diverse_neural(n3b_s)

        def merge_tasks(
            lib_sel: list[tuple[int, int, float]],
            neu_sel: list[tuple[float, int, int, float, float]],
        ) -> list[tuple[int, int, float, float, int, int]]:
            by_cp: dict[tuple[int, int], list[Any]] = {}
            for cid, pi, ps_v in lib_sel:
                fl = 0
                if all_specs[cid]["is_allpairs_extra"]:
                    fl |= BIT_M2_ALLPAIRS
                else:
                    if ps_v >= 0.20:
                        fl |= BIT_M2_LIB20
                    if ps_v >= 0.25:
                        fl |= BIT_M2_LIB25
                pn = lookup_par_score(qi, pi)
                by_cp[(cid, pi)] = [cid, pi, float(ps_v), float(pn), fl, 0]
            for rk, (_sc, cid, pi, ps_v, pn) in enumerate(neu_sel, 1):
                rec = by_cp.get((cid, pi))
                if rec is None:
                    by_cp[(cid, pi)] = [cid, pi, float(ps_v), float(pn), BIT_M1_NEURAL, rk]
                else:
                    rec[4] |= BIT_M1_NEURAL
                    rec[5] = rk
            return [tuple(v) for v in by_cp.values()]

        phase_c_tasks.append((qi, merge_tasks(lib_3a_by_q[qi], sel3a), merge_tasks(lib_3b_by_q[qi], sel3b)))

    # Phase C: Parallel 2-Step SMIRKS Enumeration
    tC = time.time()
    rows_3a_all: list[tuple[int, tuple[Any, ...]]] = []
    rows_3b_all: list[tuple[int, tuple[Any, ...]]] = []
    log("Phase C: Running deduplicated high-reach 2-step SMIRKS enumeration...")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for idx, res in enumerate(ex.map(_phase_c_worker, phase_c_tasks, chunksize=4), 1):
            qi = int(res["qi"])
            for tup in res["rows_3a"]:
                rows_3a_all.append((qi, tup))
            for tup in res["rows_3b"]:
                rows_3b_all.append((qi, tup))
            if idx % 200 == 0 or idx == 1175:
                log(f"  Phase C {idx}/1175 ({time.time() - tC:.1f}s) | 3A={len(rows_3a_all):,} 3B={len(rows_3b_all):,}")
    phase_c_s = time.time() - tC
    log(
        f"Phase C done in {phase_c_s:.1f}s | 3A={len(rows_3a_all):,} ({len(rows_3a_all)/1175:.1f}/q) "
        f"| 3B={len(rows_3b_all):,} ({len(rows_3b_all)/1175:.1f}/q)"
    )

    # Phase D: Stage-1 (ens4 + W13-C1 H1) Scoring reusing w24b + step2b_v1 caches!
    tD = time.time()
    smi_to_g: dict[str, int] = {}
    global_smis: list[str] = []

    def flatten(rows: list[tuple[int, tuple[Any, ...]]]) -> dict[str, np.ndarray]:
        n = len(rows)
        q_a = np.empty(n, dtype=np.int16)
        g_a = np.empty(n, dtype=np.int32)
        fk_a = np.empty(n, dtype=np.uint64)
        ppm_a = np.empty(n, dtype=np.float32)
        npar_a = np.empty(n, dtype=np.int16)
        ps_a = np.empty(n, dtype=np.float32)
        lo_a = np.empty(n, dtype=np.float32)
        pneu_a = np.empty(n, dtype=np.float32)
        fl_a = np.empty(n, dtype=np.uint16)
        rk1c_a = np.empty(n, dtype=np.int16)
        nrk_a = np.empty(n, dtype=np.int16)
        for i, (qi, tup) in enumerate(rows):
            s = tup[0]
            g = smi_to_g.get(s)
            if g is None:
                g = len(global_smis)
                smi_to_g[s] = g
                global_smis.append(s)
            q_a[i] = qi
            g_a[i] = g
            fk_a[i] = tup[1]
            ppm_a[i] = tup[2]
            npar_a[i] = tup[3]
            ps_a[i] = tup[4]
            lo_a[i] = tup[5]
            pneu_a[i] = tup[6]
            fl_a[i] = tup[7]
            rk1c_a[i] = min(30000, int(tup[8]))
            nrk_a[i] = min(30000, int(tup[9]))
        return {
            "q": q_a, "g": g_a, "fk": fk_a, "ppm": ppm_a, "npar": npar_a,
            "ps": ps_a, "lo": lo_a, "pneu": pneu_a, "flags": fl_a, "rk1c": rk1c_a, "nrk": nrk_a,
        }

    f3a = flatten(rows_3a_all)
    f3b = flatten(rows_3b_all)

    # Reuse caches from w24b + step2b_v1 + arm_ppm!
    needed_smis = set(global_smis)
    cache_lookup: dict[tuple[int, str], tuple[np.ndarray, float]] = {}
    smi_ck_cache: dict[str, str] = {}
    w24b_hits_3a: set[int] = set()
    w24b_hits_3b: set[int] = set()

    for cname, npz_p, smi_p in (
        ("w24b", W24B_BUILD / "prod_u2_tier01_stage1_pool.npz", W24B_BUILD / "prod_u2_tier01_unique_smiles.parquet"),
        ("mitm_v1", OUT_DIR / "arm_2step_mitm_pool.npz", OUT_DIR / "arm_2step_mitm_smiles.parquet"),
        ("ppm", OUT_DIR / "arm_ppm_pool.npz", OUT_DIR / "arm_ppm_smiles.parquet"),
    ):
        if not npz_p.is_file():
            continue
        zc = np.load(npz_p, allow_pickle=False)
        tc = pq.read_table(smi_p)
        cs = tc.column("smiles").to_pylist()
        cc = tc.column("comp_key").to_pylist()
        if cname == "w24b":
            w24b_hits_3a = set(int(x) for x in np.unique(zc["a_q"][zc["a_ans"]]))
            w24b_hits_3b = set(int(x) for x in np.unique(zc["b_q"][zc["b_ans"]]))
        keep = np.fromiter((s in needed_smis for s in cs), dtype=np.bool_, count=len(cs))
        for i in np.flatnonzero(keep).tolist():
            if cc[i]:
                smi_ck_cache[cs[i]] = str(cc[i])
        for pfx in ("a", "b"):
            qs = zc[f"{pfx}_q"]
            gs = zc[f"{pfx}_g"]
            idxs = np.flatnonzero(keep[gs])
            e4 = zc[f"{pfx}_e4"][:, idxs]
            h1 = zc[f"{pfx}_h1"][idxs]
            for j, idx in enumerate(idxs.tolist()):
                key = (int(qs[idx]), cs[int(gs[idx])])
                if key not in cache_lookup:
                    cache_lookup[key] = (e4[:, j].copy(), float(h1[j]))
        del zc

    k3a = f3a["q"].astype(np.int64) * 100_000_000 + f3a["g"].astype(np.int64)
    k3b = f3b["q"].astype(np.int64) * 100_000_000 + f3b["g"].astype(np.int64)
    uk = np.unique(np.concatenate([k3a, k3b]))
    n_uk = len(uk)
    uk_e4 = np.full((4, n_uk), np.nan, dtype=np.float32)
    uk_h1 = np.full(n_uk, np.nan, dtype=np.float32)
    filled = np.zeros(n_uk, dtype=bool)
    uq_arr = (uk // 100_000_000).astype(np.int64)
    ug_arr = (uk % 100_000_000).astype(np.int64)
    for i in range(n_uk):
        hit = cache_lookup.get((int(uq_arr[i]), global_smis[int(ug_arr[i])]))
        if hit is not None:
            uk_e4[:, i] = hit[0]
            uk_h1[i] = hit[1]
            filled[i] = True
    n_cached = int(filled.sum())
    miss = np.flatnonzero(~filled)
    if len(miss) > 0:
        mq = uq_arr[miss]
        mg = ug_arr[miss]
        uniq_mg, inv_mg = np.unique(mg, return_inverse=True)
        msmis = [global_smis[int(g)] for g in uniq_mg.tolist()]
        log(f"Phase D: Scoring {len(miss):,} uncached v2 2-step pairs ({len(msmis):,} unique SMILES; {n_cached:,} cached)...")
        e4, h1, sc_meta = C.score_candidates_ens4_h1(
            msmis, mq, inv_mg.astype(np.int32), bundle["ens4"], bundle["q_h1_logits"],
            torch_threads=min(14, args.workers),
        )
        uk_e4[:, miss] = e4
        uk_h1[miss] = h1
        filled[miss] = True
        log(f"Phase D scoring done in {sc_meta['score_wall_s']}s")

    guid_to_ck: dict[int, str] = {}
    missing_ck: list[int] = []
    for g, s in enumerate(global_smis):
        ck = smi_ck_cache.get(s)
        if ck:
            guid_to_ck[g] = ck
        else:
            missing_ck.append(g)
    if missing_ck:
        log(f"Computing exact competition_keys for {len(missing_ck):,} unique v2 2-step SMILES...")
        C.compute_comp_keys_for_uids(missing_ck, global_smis, guid_to_ck, n_threads=min(14, args.workers))

    q_acc = bundle["q_accepted_sets"]
    pool_out: dict[str, np.ndarray] = {}
    for pfx, fl, ka in (("a", f3a, k3a), ("b", f3b, k3b)):
        pos = np.searchsorted(uk, ka)
        for k_f, v_f in fl.items():
            pool_out[f"{pfx}_{k_f}"] = v_f
        pool_out[f"{pfx}_e4"] = uk_e4[:, pos]
        pool_out[f"{pfx}_h1"] = uk_h1[pos]
        pool_out[f"{pfx}_ans"] = np.fromiter(
            (guid_to_ck.get(int(g), "") in q_acc[int(q)] for q, g in zip(fl["q"].tolist(), fl["g"].tolist())),
            dtype=np.bool_,
            count=len(fl["q"]),
        )

    npz_p = OUT_DIR / "arm_2step_mitm_v2_pool.npz"
    smi_p = OUT_DIR / "arm_2step_mitm_v2_smiles.parquet"
    np.savez(npz_p, **pool_out)
    pq.write_table(
        pa.table({"smiles": global_smis, "comp_key": [guid_to_ck.get(i, "") for i in range(len(global_smis))]}),
        smi_p,
        compression="zstd",
    )

    # Rich Stage-0 rescue breakdown over w24b!
    def slice_stats(pfx: str, base_hits: set[int]) -> dict[str, Any]:
        q_a = pool_out[f"{pfx}_q"]
        ans = pool_out[f"{pfx}_ans"]
        fl = pool_out[f"{pfx}_flags"]
        nrk = pool_out[f"{pfx}_nrk"]
        rk1c = pool_out[f"{pfx}_rk1c"]
        ap = np.abs(pool_out[f"{pfx}_ppm"].astype(np.float64))
        out = {}
        slices = {
            "ALL_V2_M1_plus_M2": np.ones(len(q_a), dtype=bool),
            "M2_LibAll_dedup_120": (fl & (BIT_M2_LIB20 | BIT_M2_ALLPAIRS)) != 0,
            "M2_Lib20_step1c_only": (fl & BIT_M2_LIB20) != 0,
            "M1_Neu_M40_K200": ((fl & BIT_M1_NEURAL) != 0) & (nrk <= 40),
            "M1_Neu_M80_K200": ((fl & BIT_M1_NEURAL) != 0) & (nrk <= 80),
            "M1_Neu_M120_K200": ((fl & BIT_M1_NEURAL) != 0) & (nrk <= 120),
            "M1_Neu_M160_K200": ((fl & BIT_M1_NEURAL) != 0) & (nrk <= 160),
            "M1_Neu_M160_ppm6": ((fl & BIT_M1_NEURAL) != 0) & (nrk <= 160) & (ap <= 6.0),
            "ZERO_ISO_only": (fl & BIT_ZERO_ISO) != 0,
            "IN_1STEP_only": (fl & BIT_IN_1STEP) != 0,
            "NEW_DELTA_only": (fl & BIT_NEW_DELTA) != 0,
        }
        for sname, m in slices.items():
            hits = set(int(x) for x in np.unique(q_a[m & ans]))
            net_new = hits - base_hits
            out[sname] = {
                "cands_per_mol": round(float(m.sum()) / 1175.0, 1),
                "total_hits_q": len(hits),
                "net_new_over_w24b": len(net_new),
            }
        return out

    s3a = slice_stats("a", w24b_hits_3a)
    s3b = slice_stats("b", w24b_hits_3b)
    report = {
        "schema_version": "w26b_step2b_v2_mitm_stage0/v1",
        "elapsed_s": round(time.time() - t0, 1),
        "phase_a_s": round(phase_a_s, 1),
        "phase_b_s": round(phase_b_s, 1),
        "phase_c_s": round(phase_c_s, 1),
        "phase_d_s": round(time.time() - tD, 1),
        "max_surviving_3b_parent_tanimoto": round(max_surv_3b, 6),
        "catalog_bytes": int(cat_p.stat().st_size),
        "n_unique_smiles": len(global_smis),
        "n_cached": n_cached,
        "slices_3a": s3a,
        "slices_3b": s3b,
    }
    (RES_DIR / "step2b_v2_mitm_stage0_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("=== STEP 2B-V2 DEDUP HIGH-REACH 2-STEP MITM STAGE-0 RESCUES OVER W24B_U2 ===")
    for sname in s3b:
        log(
            f"  {sname:26s} | cands/mol={s3b[sname]['cands_per_mol']:6.1f} "
            f"| 3A netNew=+{s3a[sname]['net_new_over_w24b']:3d} | 3B netNew=+{s3b[sname]['net_new_over_w24b']:3d}"
        )


if __name__ == "__main__":
    main()
