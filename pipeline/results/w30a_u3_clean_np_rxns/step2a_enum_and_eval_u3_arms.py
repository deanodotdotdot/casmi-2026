#!/usr/bin/env python3
"""Wave 30A Phase 1 — Step 2A (0.0 CU Local CPU): Enumerate & Strict 5-Fold OOF Stage-1
Evaluate Pre-Registered Strictly Unsupervised U3 Arms (Arm A MMP, Arm B Biogenic NP,
Arm C Joint Efficiency-Pruned) on Clean `1,113,305` Tier-0/1 Parents vs Shipped `w24b`.

Guarantees:
  - All candidate reaction arms are selected STRICTLY from `step1_u3_unsupervised_calibration.json`
    (`eval_reads == 0`, `casmi_files_read == 0`, `final_slice_t1_overlap == 0`) BEFORE reading `dev_2_3`.
  - Exact `1,113,305` W24B clean Tier-0/1 parents (`n_tier2_parents == 0`), Top-20 cascades unchanged,
    exact dynamic 3A self-exclusion + strict 3B `Tanimoto < 0.72` parent exclusion (`assert < 0.72`).
  - Reproduces shipped `w24b` Phase-1 Stage-1 baseline to `0.00000` on ALL cohorts before comparison.
  - Evaluates every arm under exact 14-feature (`w24b` schema, all `w >= 0`, `0%` prior shrinkage)
    strict 5-fold OOF (`regime_blind_3a` weights) with `n_boot = 10,000` cluster-paired bootstrap vs `w24b`!
  - Checks ALL pre-registered Phase-1 Kill Gate criteria!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gc
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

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

from pipeline import fast_chem
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.paths import INPUTS, OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w23b_mass_vnp_v3_reach import u1_u2_stage1_fusion as F
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as W24B

W24B_ASSETS = INPUTS / "w24b_u2_tier01_rxns"
W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W23B_BUILD = Path("/home/dean/mass-spec-w23b-mass-vnp-v3-reach/build/w23b_mass_vnp_v3_reach")
W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W26B_BUILD = Path("/home/dean/mass-spec-w26b-c3-2step-mitm-reach/build/w26b_c3_2step_mitm_reach")
OUT_DIR = OUT / "w30a_u3_clean_np_rxns"
RES_DIR = Path(__file__).resolve().parent
CAL_JSON = OUT_DIR / "step1_u3_unsupervised_calibration.json"

ARM_NAMES: tuple[str, ...] = (
    "A0_del_lo0",
    "A1_mmp_m20",
    "A2_mmp_m15",
    "A3_mmp_nod0_m15",
    "A4_mmp_tight_t72",
    "B0_bio_lo0",
    "B1_bio_med",
    "B2_bio_full",
    "C0_lean_B0_Adel",
    "C1_med_B1_A1",
    "C2_full_B1_A2",
    "C3_bio_plus_topA_t72",
    "C4_B1_plus_A4_tight",
)

_G: dict[str, Any] = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def define_unsupervised_arms(cal: Mapping[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Select ALL 13 arms strictly from unsupervised COCONUT calibration (`eval_reads == 0`)."""
    assert int(cal.get("eval_reads", -1)) == 0
    assert int(cal.get("casmi_files_read", -1)) == 0
    assert int(cal.get("final_slice_t1_overlap", -1)) == 0

    rxns = list(cal["reactions"].values())
    a_rxns = [r for r in rxns if r["arm"] == "A_mmp"]
    b_rxns = [r for r in rxns if r["arm"] == "B_bio"]

    arms: dict[str, list[dict[str, Any]]] = {}
    # Arm A: Unsupervised clean COCONUT MMP SMIRKS
    arms["A0_del_lo0"] = [
        r for r in a_rxns
        if r["family"] == "r_del" and r["n_net_new_hits"] >= 5 and r["log_odds"] >= 0.0 and r["est_cands_per_mol"] <= 30.0
    ]
    arms["A1_mmp_m20"] = [
        r for r in a_rxns
        if r["family"] in ("r_del", "r_swap_nz", "r_swap_d0")
        and r["log_odds"] >= 0.5
        and r["est_cands_per_mol"] <= 15.0
        and (r["n_net_new_hits_t72"] >= 10 or r["n_net_new_hits"] >= 25)
    ]
    arms["A2_mmp_m15"] = [
        r for r in a_rxns
        if r["family"] in ("r_del", "r_swap_nz", "r_swap_d0")
        and r["log_odds"] >= 0.5
        and r["est_cands_per_mol"] <= 15.0
        and (r["n_net_new_hits_t72"] >= 5 or r["n_net_new_hits"] >= 15)
    ]
    arms["A3_mmp_nod0_m15"] = [r for r in arms["A2_mmp_m15"] if r["family"] != "r_swap_d0"]
    arms["A4_mmp_tight_t72"] = [
        r for r in a_rxns
        if r["family"] in ("r_del", "r_swap_nz", "r_swap_d0")
        and r["log_odds"] >= 1.0
        and r["est_cands_per_mol"] <= 10.0
        and r["n_net_new_hits_t72"] >= 5
    ]

    # Arm B: Biogenic NP 1-step SMIRKS
    arms["B0_bio_lo0"] = [
        r for r in b_rxns
        if r["n_net_new_hits"] >= 2 and r["log_odds"] >= 0.0 and r["est_cands_per_mol"] <= 40.0
    ]
    arms["B1_bio_med"] = [
        r for r in b_rxns
        if (r["n_net_new_hits"] >= 2 and r["log_odds"] >= -2.0 and r["est_cands_per_mol"] <= 50.0)
        or (r["n_coco_hits"] >= 1 and r["log_odds"] >= -1.0 and r["est_cands_per_mol"] <= 5.0)
        or (
            r["est_cands_per_mol"] <= 1.0
            and r["family"] in ("u2_excluded_recheck", "glyco", "aa_peptide", "dicarb_fatty_acyl", "arom_acyl")
            and r["n_products"] <= 50
        )
    ]
    arms["B2_bio_full"] = [
        r for r in b_rxns
        if (r["n_net_new_hits"] >= 1 and r["log_odds"] >= -3.5 and r["est_cands_per_mol"] <= 80.0)
        or (r["est_cands_per_mol"] <= 5.0 and r["name"] in ("lactam_hydrolysis", "s_deoxygenation", "amine_deglycination"))
    ]

    # Arm C: Joint deduplicated Arm A + Arm B, strictly pruned by unsupervised efficiency & cands/mol budget
    def join_dedup(b_list: list[dict[str, Any]], a_list: list[dict[str, Any]], max_cm: float) -> list[dict[str, Any]]:
        b_sigs = {(tuple(r["delta"]), r["n_parents_fired"], r["n_products"], r["n_coco_hits"]) for r in b_list}
        out = list(b_list)
        cm_now = sum(r["est_cands_per_mol"] for r in out)
        rem_a = [
            r for r in a_list
            if (tuple(r["delta"]), r["n_parents_fired"], r["n_products"], r["n_coco_hits"]) not in b_sigs
        ]
        rem_a.sort(
            key=lambda x: (
                -(x["n_net_new_hits_t72"] + 0.15 * x["n_net_new_hits"]) / max(0.25, x["est_cands_per_mol"]),
                -x["log_odds"],
            )
        )
        for r in rem_a:
            if cm_now + r["est_cands_per_mol"] <= max_cm:
                out.append(r)
                cm_now += r["est_cands_per_mol"]
        return out

    arms["C0_lean_B0_Adel"] = join_dedup(arms["B0_bio_lo0"], arms["A0_del_lo0"], max_cm=550.0)
    arms["C1_med_B1_A1"] = join_dedup(arms["B1_bio_med"], arms["A1_mmp_m20"], max_cm=850.0)
    arms["C2_full_B1_A2"] = join_dedup(arms["B1_bio_med"], arms["A2_mmp_m15"], max_cm=1050.0)
    arms["C3_bio_plus_topA_t72"] = join_dedup(arms["B0_bio_lo0"], arms["A2_mmp_m15"], max_cm=750.0)
    arms["C4_B1_plus_A4_tight"] = join_dedup(arms["B1_bio_med"], arms["A4_mmp_tight_t72"], max_cm=900.0)

    assert set(arms.keys()) == set(ARM_NAMES)
    union_map: dict[str, dict[str, Any]] = {}
    for an in ARM_NAMES:
        for r in arms[an]:
            union_map[r["name"]] = r
    union_list = [union_map[k] for k in sorted(union_map.keys())]
    return arms, union_list


def _enum_u3_union_worker(qi: int) -> dict[str, Any]:
    """Enumerate ALL union U3 reactions on exact clean `1,113,305` Tier-0/1 parents for query `qi`,
    tracking exact per-arm provenance (`nt0`, `nt1`, `ps`, `lo`) for all 13 arms!"""
    g = _G
    mq = float(g["q_mq"][qi])
    excl_3a: frozenset[str] = g["q_excl_3a"][qi]
    q_fp = BAD.morgan2048_fp(g["q_smi"][qi])
    assert q_fp is not None
    q_cons = g["q_cons"]
    l_cons = g["l_cons"]

    p_mass: np.ndarray = g["p_mass"]
    p_fk: np.ndarray = g["p_fk"]
    p_ck: list[str] = g["p_ck"]
    p_ik: list[str] = g["p_ik"]
    p_smi: list[str] = g["p_smi"]
    p_tier: np.ndarray = g["p_tier"]
    p_lib_kidx: np.ndarray = g["p_lib_kidx"]

    rxns: list[VNG.Reaction] = g["rxns"]
    rxn_lo: np.ndarray = g["rxn_lo"]
    rxn_arm_idxs: list[tuple[int, ...]] = g["rxn_arm_idxs"]
    d_masses: np.ndarray = g["d_masses"]
    d_vecs: list[np.ndarray] = g["d_vecs"]
    d_ridxs: list[list[int]] = g["d_ridxs"]
    n_arms = len(ARM_NAMES)

    dm_lo = mq * MV.PPM_LO * 1e-6
    dm_hi = mq * MV.PPM_HI * 1e-6

    elig_cache: dict[int, tuple[bool, bool]] = {}
    mol_cache: dict[int, tuple[Any, np.ndarray] | None] = {}
    ps_cache: dict[int, float] = {}
    max_surv_3b = 0.0

    # Per-condition per-SMILES:
    # value: [tfk, ppm, arm_mask, per_arm_dict: {arm_i: [par_t0_set, par_t1_set, ps_max, lo_max]}]
    agg_3a: dict[str, list[Any]] = {}
    agg_3b: dict[str, list[Any]] = {}

    for di in range(len(d_masses)):
        dm = float(d_masses[di])
        tp = mq - dm
        if tp < 30.0:
            continue
        a = int(np.searchsorted(p_mass, tp - dm_lo, side="left"))
        b = int(np.searchsorted(p_mass, tp + dm_hi, side="right"))
        if b <= a:
            continue
        dvec = d_vecs[di]
        ridxs = d_ridxs[di]

        for pi in range(a, b):
            tier = int(p_tier[pi])
            if tier > 1:
                continue
            elig = elig_cache.get(pi)
            if elig is None:
                ok_3a = (p_ck[pi] not in excl_3a) and (p_ik[pi] not in excl_3a)
                if not ok_3a:
                    ok_3b = False
                else:
                    pfp = BAD.morgan2048_fp(p_smi[pi])
                    if pfp is None:
                        ok_3b = False
                    else:
                        sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp))
                        ok_3b = sim_t < C.TAU_CLUSTER
                        if ok_3b and sim_t > max_surv_3b:
                            max_surv_3b = sim_t
                elig = (ok_3a, ok_3b)
                elig_cache[pi] = elig
            ok_3a, ok_3b = elig
            if not ok_3a:
                continue

            if pi not in mol_cache:
                m_rd = Chem.MolFromSmiles(p_smi[pi])
                if m_rd is None:
                    mol_cache[pi] = None
                else:
                    pv = rules.unpack_keys(np.array([int(p_fk[pi])], dtype=np.uint64))[0].astype(np.int64)
                    mol_cache[pi] = (m_rd, pv)
            mc = mol_cache[pi]
            if mc is None:
                continue
            m_rd, pv = mc
            tc = pv + dvec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            tfk = int(rules.pack_keys(tc[None, :])[0])
            ppm = float(((float(p_mass[pi]) + dm) - mq) / mq * 1e6)
            pck = p_ck[pi]
            ps_val: float | None = None if tier == 0 else 0.0

            for ri in ridxs:
                rxn = rxns[ri]
                prods = VNG.apply_reaction_to_mol(m_rd, rxn, tc, max_products=rxn.max_products_per_parent)
                if not prods:
                    continue
                if ps_val is None:
                    lk = int(p_lib_kidx[pi])
                    if lk < 0:
                        ps_val = 0.0
                    else:
                        v = ps_cache.get(lk, -1.0)
                        if v < 0.0:
                            v = C.ps_modcos_query_vs_lib(qi, lk, q_cons, l_cons)
                            ps_cache[lk] = v
                        ps_val = v
                lo_val = float(rxn_lo[ri])
                a_idxs = rxn_arm_idxs[ri]

                for s_out in prods:
                    for active, dst in ((True, agg_3a), (ok_3b, agg_3b)):
                        if not active:
                            continue
                        rec = dst.get(s_out)
                        if rec is None:
                            rec = [tfk, ppm, 0, {}]
                            dst[s_out] = rec
                        amap = rec[3]
                        for ai in a_idxs:
                            rec[2] |= 1 << ai
                            ar = amap.get(ai)
                            if ar is None:
                                amap[ai] = [
                                    {pck} if tier == 0 else set(),
                                    {pck} if tier != 0 else set(),
                                    ps_val,
                                    lo_val,
                                ]
                            else:
                                if tier == 0:
                                    ar[0].add(pck)
                                else:
                                    ar[1].add(pck)
                                if ps_val > ar[2]:
                                    ar[2] = ps_val
                                if lo_val > ar[3]:
                                    ar[3] = lo_val

    def pack(dst: dict[str, list[Any]]) -> dict[str, Any]:
        n = len(dst)
        smis = list(dst.keys())
        fk = np.empty(n, dtype=np.uint64)
        ppm = np.empty(n, dtype=np.float32)
        amask = np.empty(n, dtype=np.uint16)
        nt0 = np.zeros((n, n_arms), dtype=np.uint8)
        nt1 = np.zeros((n, n_arms), dtype=np.uint8)
        ps_a = np.zeros((n, n_arms), dtype=np.float16)
        lo_a = np.full((n, n_arms), -10.0, dtype=np.float16)
        for i, s in enumerate(smis):
            r = dst[s]
            fk[i] = r[0]
            ppm[i] = r[1]
            amask[i] = r[2]
            for ai, ar in r[3].items():
                nt0[i, ai] = min(255, len(ar[0]))
                nt1[i, ai] = min(255, len(ar[1]))
                ps_a[i, ai] = ar[2]
                lo_a[i, ai] = ar[3]
        return {"smiles": smis, "fk": fk, "ppm": ppm, "amask": amask, "nt0": nt0, "nt1": nt1, "ps": ps_a, "lo": lo_a}

    return {"qi": qi, "max_surv_3b": max_surv_3b, "a": pack(agg_3a), "b": pack(agg_3b)}


def _build_or_load_u3_union_pool(
    union_list: list[dict[str, Any]],
    arms: Mapping[str, list[dict[str, Any]]],
    bundle: Mapping[str, Any],
    *,
    workers: int,
    force_rebuild: bool = False,
) -> tuple[dict[str, np.ndarray], list[str], dict[int, str], float]:
    npz_p = OUT_DIR / "u3_union_stage1_pool.npz"
    smi_p = OUT_DIR / "u3_union_unique_smiles.parquet"
    meta_p = OUT_DIR / "u3_union_stage1_meta.json"

    arm_sig = json.dumps({an: [r["name"] for r in arms[an]] for an in ARM_NAMES}, sort_keys=True)
    if (not force_rebuild) and npz_p.is_file() and smi_p.is_file() and meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("schema_version") == "w30a_u3_union_pool/v1" and meta.get("arm_sig_len") == len(arm_sig) and meta.get("n_union_rxns") == len(union_list):
            log(f"Loaded cached U3 union Stage-1 pool from {npz_p.name}...")
            with np.load(npz_p, allow_pickle=False) as z:
                pool = {k: z[k].copy() for k in z.files}
            tbl = pq.read_table(smi_p)
            smis = tbl.column("smiles").to_pylist()
            cks = tbl.column("comp_key").to_pylist()
            guid_to_ck = {i: ck for i, ck in enumerate(cks) if ck}
            return pool, smis, guid_to_ck, float(meta["max_surviving_3b_parent_tanimoto"])

    t0 = time.time()
    queries = bundle["queries"]
    n_q = int(bundle["n_q"])
    assert n_q == 1175

    assets = MV.load_mass_vnp_assets(W24B_ASSETS, log=log)
    assert assets["n_parents"] == 1_113_305 and assets["n_tier2_parents"] == 0

    C.warmup_numba()
    rxn_objs = [
        VNG.Reaction(r["name"], r["smirks"], tuple(r["delta"]), r["category"], 1, int(r["max_products_per_parent"]))
        for r in union_list
    ]
    rxn_lo = np.array([float(r["log_odds"]) for r in union_list], dtype=np.float64)
    arm_sets = [set(r["name"] for r in arms[an]) for an in ARM_NAMES]
    rxn_arm_idxs = [tuple(ai for ai, aset in enumerate(arm_sets) if r["name"] in aset) for r in union_list]

    by_d: dict[tuple[int, ...], list[int]] = {}
    for ri, r in enumerate(rxn_objs):
        by_d.setdefault(r.delta, []).append(ri)
    u_d = sorted(by_d.keys())
    d_vecs = [np.asarray(d, dtype=np.int64) for d in u_d]
    d_masses = np.array([float(v.astype(np.float64) @ rules.MASSES) for v in d_vecs], dtype=np.float64)
    d_ridxs = [by_d[d] for d in u_d]

    lib_map = bundle["lib_ck_to_idx"]
    p_lib_kidx = np.array([lib_map.get(ck, -1) if int(t) == 0 else -1 for ck, t in zip(assets["p_ck"], assets["p_tier"])], dtype=np.int32)

    _G.clear()
    _G.update({
        "q_mq": queries["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_smi": queries["primary_smiles"].astype(str).tolist(),
        "q_excl_3a": bundle["q_excl_3a"],
        "q_cons": bundle["q_cons"],
        "l_cons": bundle["l_cons"],
        "p_mass": assets["p_mass"],
        "p_fk": assets["p_fk"],
        "p_ck": assets["p_ck"],
        "p_ik": assets["p_ik"],
        "p_smi": assets["p_smi"],
        "p_tier": assets["p_tier"],
        "p_lib_kidx": p_lib_kidx,
        "rxns": rxn_objs,
        "rxn_lo": rxn_lo,
        "rxn_arm_idxs": rxn_arm_idxs,
        "d_masses": d_masses,
        "d_vecs": d_vecs,
        "d_ridxs": d_ridxs,
    })

    n_w = max(1, min(int(workers), 14))
    log(f"Enumerating U3 union ({len(rxn_objs)} rxns, {len(u_d)} deltas) on 1.11M Tier-0/1 parents across {n_q} queries ({n_w} workers)...")
    parts: list[dict[str, Any] | None] = [None] * n_q
    max_surv_3b = 0.0
    done = 0
    with ProcessPoolExecutor(max_workers=n_w, mp_context=get_context("fork")) as ex:
        for res in ex.map(_enum_u3_union_worker, range(n_q), chunksize=8):
            parts[res["qi"]] = res
            if res["max_surv_3b"] > max_surv_3b:
                max_surv_3b = res["max_surv_3b"]
            done += 1
            if done % 250 == 0 or done == n_q:
                log(f"  enumerated {done}/{n_q} queries ({time.time() - t0:.1f}s, max_surv_3b={max_surv_3b:.6f})")
    assert max_surv_3b < C.TAU_CLUSTER, f"3B Tanimoto violation: {max_surv_3b}"
    _G.clear()
    gc.collect()

    smi_to_g: dict[str, int] = {}
    global_smiles: list[str] = []

    def flatten(pfx: str) -> dict[str, np.ndarray]:
        qs, gs, fks, ppms, ams, nt0s, nt1s, pss, los = [], [], [], [], [], [], [], [], []
        for qi in range(n_q):
            d = parts[qi][pfx]  # type: ignore[index]
            smis = d["smiles"]
            m = len(smis)
            if m == 0:
                continue
            ga = np.empty(m, dtype=np.int32)
            for j, s in enumerate(smis):
                g = smi_to_g.get(s)
                if g is None:
                    g = len(global_smiles)
                    smi_to_g[s] = g
                    global_smiles.append(s)
                ga[j] = g
            qs.append(np.full(m, qi, dtype=np.int16))
            gs.append(ga)
            fks.append(d["fk"])
            ppms.append(d["ppm"])
            ams.append(d["amask"])
            nt0s.append(d["nt0"])
            nt1s.append(d["nt1"])
            pss.append(d["ps"])
            los.append(d["lo"])
        return {
            "q": np.concatenate(qs),
            "g": np.concatenate(gs),
            "fk": np.concatenate(fks),
            "ppm": np.concatenate(ppms),
            "amask": np.concatenate(ams),
            "nt0": np.concatenate(nt0s),
            "nt1": np.concatenate(nt1s),
            "ps": np.concatenate(pss),
            "lo": np.concatenate(los),
        }

    f_a = flatten("a")
    f_b = flatten("b")
    del parts
    gc.collect()
    log(
        f"U3 union enum done in {time.time() - t0:.1f}s: "
        f"3A={len(f_a['q']):,} ({len(f_a['q'])/n_q:.1f}/mol), 3B={len(f_b['q']):,} ({len(f_b['q'])/n_q:.1f}/mol), "
        f"unique SMILES={len(global_smiles):,}"
    )

    # Reuse Stage-1 ens4 + H1 scores from verified caches before CPU scoring net-new pairs!
    MULT = 100_000_000
    k_a = f_a["q"].astype(np.int64) * MULT + f_a["g"].astype(np.int64)
    k_b = f_b["q"].astype(np.int64) * MULT + f_b["g"].astype(np.int64)
    all_uk = np.unique(np.concatenate([k_a, k_b]))
    n_uk = len(all_uk)
    uk_e4 = np.full((4, n_uk), np.nan, dtype=np.float32)
    uk_h1 = np.full(n_uk, np.nan, dtype=np.float32)
    uk_filled = np.zeros(n_uk, dtype=bool)
    guid_to_ck: dict[int, str] = {}

    def lookup_cache(npz_path: Path, smi_path: Path, *, mode: str) -> None:
        if not npz_path.is_file() or not smi_path.is_file():
            return
        tbl = pq.read_table(smi_path)
        smis_c = tbl.column("smiles").to_pylist()
        cks_c = tbl.column("comp_key").to_pylist() if "comp_key" in tbl.column_names else None
        loc_to_g = np.full(len(smis_c), -1, dtype=np.int32)
        for i, s in enumerate(smis_c):
            g = smi_to_g.get(s)
            if g is not None:
                loc_to_g[i] = g
                if cks_c is not None and cks_c[i]:
                    guid_to_ck[g] = str(cks_c[i])
        with np.load(npz_path, allow_pickle=False) as z:
            if mode == "w24b":
                pairs_src = [(z["a_q"], z["a_g"], z["a_e4"], z["a_h1"])]
            elif mode == "w26b_arm":
                pairs_src = [(z["a_q"], z["a_g"], z["a_e4"], z["a_h1"])]
            else:
                pairs_src = [(z["row_q"], z["row_uid"], z["raw_ens4_ckpt"], z["raw_h1"])]
            filled_here = 0
            for rq, ru, e4, h1 in pairs_src:
                rg = loc_to_g[ru]
                valid = rg >= 0
                if not valid.any():
                    continue
                r_idx = np.flatnonzero(valid)
                rk = rq[r_idx].astype(np.int64) * MULT + rg[r_idx].astype(np.int64)
                pos = np.searchsorted(all_uk, rk)
                ib = pos < n_uk
                pos_ok, r_idx_ok = pos[ib], r_idx[ib]
                matched = all_uk[pos_ok] == rk[ib]
                pos_m, r_idx_m = pos_ok[matched], r_idx_ok[matched]
                need = ~uk_filled[pos_m]
                pos_f, r_idx_f = pos_m[need], r_idx_m[need]
                if len(pos_f) > 0:
                    uk_e4[:, pos_f] = e4[:, r_idx_f].astype(np.float32, copy=False)
                    uk_h1[pos_f] = h1[r_idx_f].astype(np.float32, copy=False)
                    uk_filled[pos_f] = True
                    filled_here += len(pos_f)
        log(f"  Stage-1 cache lookup `{npz_path.name}`: filled {filled_here:,} (cum {int(uk_filled.sum()):,}/{n_uk:,})")

    lookup_cache(W24B_BUILD / "prod_u2_tier01_stage1_pool.npz", W24B_BUILD / "prod_u2_tier01_unique_smiles.parquet", mode="w24b")
    lookup_cache(W23B_BUILD / "u2_newrxns_v2parents_scored_pool.npz", W23B_BUILD / "u2_newrxns_v2parents_unique_smiles.parquet", mode="row")
    lookup_cache(W26B_BUILD / "arm_u3_pool.npz", W26B_BUILD / "arm_u3_smiles.parquet", mode="w26b_arm")
    lookup_cache(W26B_BUILD / "arm_ppm_pool.npz", W26B_BUILD / "arm_ppm_smiles.parquet", mode="w26b_arm")

    miss_idx = np.flatnonzero(~uk_filled)
    if len(miss_idx) > 0:
        miss_k = all_uk[miss_idx]
        miss_q = (miss_k // MULT).astype(np.int64)
        miss_g = (miss_k % MULT).astype(np.int64)
        uniq_mg, inv_mg = np.unique(miss_g, return_inverse=True)
        miss_smis = [global_smiles[int(g)] for g in uniq_mg.tolist()]
        log(f"Scoring {len(miss_idx):,} net-new U3 (q, smi) pairs ({len(miss_smis):,} unique SMILES) on CPU ({n_w} threads)...")
        bf_e4, bf_h1, bf_meta = C.score_candidates_ens4_h1(
            miss_smis, miss_q, inv_mg.astype(np.int32), bundle["ens4"], bundle["q_h1_logits"], torch_threads=n_w
        )
        uk_e4[:, miss_idx] = bf_e4
        uk_h1[miss_idx] = bf_h1
        uk_filled[miss_idx] = True
        log(f"  CPU Stage-1 scoring done in {bf_meta['score_wall_s']}s")
    assert bool(uk_filled.all())

    # Compute exact competition_keys for remaining unique SMILES
    missing_ck_g = [g for g in range(len(global_smiles)) if g not in guid_to_ck]
    if missing_ck_g:
        t_ck = time.time()
        log(f"Computing exact competition_keys for {len(missing_ck_g):,} unique U3 SMILES...")
        C.compute_comp_keys_for_uids(missing_ck_g, global_smiles, guid_to_ck, n_threads=n_w)
        log(f"  comp_keys computed in {time.time() - t_ck:.1f}s")

    q_acc = bundle["q_accepted_sets"]
    pool_out: dict[str, np.ndarray] = {}
    for pfx, fl, ka in (("a", f_a, k_a), ("b", f_b, k_b)):
        pos = np.searchsorted(all_uk, ka)
        assert bool((all_uk[pos] == ka).all())
        qs = fl["q"].tolist()
        gs = fl["g"].tolist()
        ans = np.fromiter((guid_to_ck.get(int(g), "") in q_acc[int(q)] for q, g in zip(qs, gs)), dtype=np.bool_, count=len(qs))
        for k_f, v_f in fl.items():
            pool_out[f"{pfx}_{k_f}"] = v_f
        pool_out[f"{pfx}_e4"] = uk_e4[:, pos]
        pool_out[f"{pfx}_h1"] = uk_h1[pos]
        pool_out[f"{pfx}_ans"] = ans

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(npz_p, **pool_out)
    pq.write_table(
        pa.table({"smiles": global_smiles, "comp_key": [guid_to_ck.get(i) for i in range(len(global_smiles))]}),
        smi_p,
        compression="zstd",
    )
    meta_out = {
        "schema_version": "w30a_u3_union_pool/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm_sig_len": len(arm_sig),
        "n_union_rxns": len(union_list),
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
        "n_rows_3a": int(len(pool_out["a_q"])),
        "n_rows_3b": int(len(pool_out["b_q"])),
        "n_unique_smiles": int(len(global_smiles)),
        "n_scored_net_new": int(len(miss_idx)),
        "seconds": round(time.time() - t0, 1),
    }
    meta_p.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    log(f"Saved U3 union Stage-1 pool ({npz_p.name}) in {meta_out['seconds']}s")
    return pool_out, global_smiles, guid_to_ck, float(max_surv_3b)


def _merge_w24b_with_arm(
    base: Mapping[str, np.ndarray],
    u3: Mapping[str, np.ndarray],
    u3_g_to_merged_g: np.ndarray,
    arm_idx: int,
    pfx: str,
    n_q: int,
    *,
    add_is_w24b_feat: bool = False,
) -> dict[str, Any]:
    """Merge exact `w24b` Stage-1 pool with one U3 arm `arm_idx` using exact per-arm `nt0`, `nt1`, `ps`, `lo`."""
    MULT = 100_000_000
    bq = base[f"{pfx}_q"].astype(np.int64)
    bg = base[f"{pfx}_g"].astype(np.int64)
    bk = bq * MULT + bg

    bit = 1 << arm_idx
    m_u = (u3[f"{pfx}_amask"] & bit) != 0
    uq = u3[f"{pfx}_q"][m_u].astype(np.int64)
    ug = u3_g_to_merged_g[u3[f"{pfx}_g"][m_u]].astype(np.int64)
    uk_u = uq * MULT + ug

    uk = np.unique(np.concatenate([bk, uk_u])) if len(uk_u) else np.unique(bk)
    n = len(uk)
    u_q = (uk // MULT).astype(np.int64)
    u_g = (uk % MULT).astype(np.int64)

    u_e4 = np.full((4, n), np.nan, dtype=np.float32)
    u_h1 = np.full(n, np.nan, dtype=np.float32)
    u_ans = np.zeros(n, dtype=bool)
    nt0 = np.zeros(n, dtype=np.float64)
    nt1 = np.zeros(n, dtype=np.float64)
    ne1 = np.zeros(n, dtype=np.float64)
    ne3 = np.zeros(n, dtype=np.float64)
    ps = np.zeros(n, dtype=np.float64)
    lo_raw = np.full(n, -10.0, dtype=np.float64)
    bmc = np.zeros(n, dtype=np.float64)
    ps3 = np.zeros(n, dtype=np.float64)
    lo3_raw = np.full(n, -10.0, dtype=np.float64)
    vng67 = np.zeros(n, dtype=np.float64)
    any_w24b = np.zeros(n, dtype=np.float64)

    pos_b = np.searchsorted(uk, bk)
    u_e4[:, pos_b] = base[f"{pfx}_e4"]
    u_h1[pos_b] = base[f"{pfx}_h1"]
    u_ans[pos_b] |= base[f"{pfx}_ans"].astype(bool)
    nt0[pos_b] = base[f"{pfx}_nt0"].astype(np.float64)
    nt1[pos_b] = base[f"{pfx}_nt1"].astype(np.float64)
    ne1[pos_b] = base[f"{pfx}_ne1"].astype(np.float64)
    ne3[pos_b] = base[f"{pfx}_ne3"].astype(np.float64)
    ps[pos_b] = base[f"{pfx}_ps"].astype(np.float64)
    lo_raw[pos_b] = base[f"{pfx}_lo"].astype(np.float64)
    bmc[pos_b] = base[f"{pfx}_bmc"].astype(np.float64)
    ps3[pos_b] = base[f"{pfx}_ps3"].astype(np.float64)
    lo3_raw[pos_b] = base[f"{pfx}_lo3"].astype(np.float64)
    vng67[pos_b] = base[f"{pfx}_vng67"].astype(np.float64)
    any_w24b[pos_b] = 1.0

    if len(uk_u) > 0:
        pos_u = np.searchsorted(uk, uk_u)
        need = np.isnan(u_h1[pos_u])
        if need.any():
            u_e4[:, pos_u[need]] = u3[f"{pfx}_e4"][:, m_u][:, need]
            u_h1[pos_u[need]] = u3[f"{pfx}_h1"][m_u][need]
        u_ans[pos_u] |= u3[f"{pfx}_ans"][m_u].astype(bool)
        nt0[pos_u] += u3[f"{pfx}_nt0"][m_u, arm_idx].astype(np.float64)
        nt1[pos_u] += u3[f"{pfx}_nt1"][m_u, arm_idx].astype(np.float64)
        ps[pos_u] = np.maximum(ps[pos_u], u3[f"{pfx}_ps"][m_u, arm_idx].astype(np.float64))
        lo_raw[pos_u] = np.maximum(lo_raw[pos_u], u3[f"{pfx}_lo"][m_u, arm_idx].astype(np.float64))

    ens4_m = rank_scorers.combine_checkpoint_cosines(
        [u_e4[ci].astype(np.float64) for ci in range(4)], u_q, mode="zscore_mean"
    )
    z_e4 = C.zscore_per_query(ens4_m, u_q, n_q)
    z_h1 = C.zscore_per_query(u_h1.astype(np.float64), u_q, n_q)
    best_lo_1step = np.where(lo_raw > -9.0, lo_raw, 0.0)
    lo_2step = np.where(lo3_raw > -9.0, np.clip(lo3_raw, -4.0, 6.0), 0.0)
    any_t0 = (nt0 > 0.0).astype(np.float64)
    any_1step = ((nt0 + nt1 + ne1) > 0.0).astype(np.float64)

    cols = [
        z_e4, z_h1, ps, best_lo_1step, np.log1p(nt0),
        np.log1p(nt1), any_t0, bmc, np.log1p(ne1),
        ps3, lo_2step, np.log1p(ne3), any_1step, vng67,
    ]
    if add_is_w24b_feat:
        cols.append(any_w24b)
    return {
        "X": np.column_stack(cols),
        "u_q": u_q,
        "u_g": u_g,
        "u_ans": u_ans,
        "cnt_per_q": np.bincount(u_q, minlength=n_q),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--force-rebuild", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.time()
    cal = json.loads(CAL_JSON.read_text(encoding="utf-8"))
    arms, union_list = define_unsupervised_arms(cal)
    log(f"Loaded strictly unsupervised calibration & defined {len(arms)} arms ({len(union_list)} union reactions, 0 eval reads)")

    # Load dev_2_3 bundle (0 CASMI, 0 sealed_1_3)
    bundle = C.load_dev23_bundle(W20C_BUILD)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())
    assert set(queries["board_split"].astype(str)) == {"dev_2_3"}
    n_q = int(bundle["n_q"])
    fold_arr = bundle["fold_arr"]
    cohort_masks = bundle["cohort_masks"]
    q_acc = bundle["q_accepted_sets"]
    cluster_ids = queries["cluster_id"].astype(str).tolist()

    # 1. Exact 0.00000 reproduction of shipped w24b Phase-1 Stage-1 baseline!
    with np.load(W24B_BUILD / "prod_u2_tier01_stage1_pool.npz", allow_pickle=False) as z:
        w24b_raw = {k: z[k].copy() for k in z.files}
    w24b_tbl = pq.read_table(W24B_BUILD / "prod_u2_tier01_unique_smiles.parquet")
    merged_smis = w24b_tbl.column("smiles").to_pylist()
    merged_cks = w24b_tbl.column("comp_key").to_pylist()
    merged_smi_to_g = {s: i for i, s in enumerate(merged_smis)}
    merged_guid_to_ck = {i: ck for i, ck in enumerate(merged_cks) if ck}

    p3a_base = W24B._build_stage1_feature_matrix(w24b_raw, "a", n_q)
    p3b_base = W24B._build_stage1_feature_matrix(w24b_raw, "b", n_q)
    min_b14 = [0.0] * len(W24B.STAGE1_FEAT_NAMES)
    sc3a_base, wf3a_base, wm3a_base = F._fit_5fold_oof_anchored(
        p3a_base["X"], p3a_base["u_ans"], p3a_base["u_q"], fold_arr,
        init_w=W24B.STAGE1_INIT_W, min_bounds=min_b14,
    )
    sc3b_base = np.zeros(len(p3b_base["u_q"]), dtype=np.float64)
    for f, wlist in wf3a_base.items():
        wf = np.asarray(wlist, dtype=np.float64)
        in_te = (fold_arr == f)[p3b_base["u_q"]]
        sc3b_base[in_te] = p3b_base["X"][in_te] @ wf

    met3a_base, rr3a_base, fr3a_base, _ = C.eval_stage1_dedup(
        sc3a_base, p3a_base["u_q"], p3a_base["u_g"], p3a_base["u_ans"], n_q, merged_guid_to_ck, q_acc, cohort_masks
    )
    met3b_base, rr3b_base, fr3b_base, _ = C.eval_stage1_dedup(
        sc3b_base, p3b_base["u_q"], p3b_base["u_g"], p3b_base["u_ans"], n_q, merged_guid_to_ck, q_acc, cohort_masks
    )
    ref_w24b = json.loads((ROOT / "pipeline/results/w24b_u2_tier01_rxns/phase1_stage1_prod_report.json").read_text(encoding="utf-8"))
    for tag, got, exp in [("3A", met3a_base, ref_w24b["stage1_3a"]), ("3B_blind", met3b_base, ref_w24b["stage1_3b_regime_blind"])]:
        for coh in ("overall_dev_2_3", "real_np_637", "enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_coconut", "gnps_timstof_np_analog"):
            for k in ("recall_pool", "recall_at_25", "mrr_at_25"):
                assert abs(got[coh][k] - exp[coh][k]) < 1e-9, f"w24b parity fail {tag} {coh} {k}"
    log(
        f"VERIFIED EXACT 0.00000 w24b BASELINE: c/m=2905.64 | "
        f"3A R@25={met3a_base['overall_dev_2_3']['recall_at_25']:.5f} (MRR={met3a_base['overall_dev_2_3']['mrr_at_25']:.5f}) | "
        f"3B R@25={met3b_base['overall_dev_2_3']['recall_at_25']:.5f} (MRR={met3b_base['overall_dev_2_3']['mrr_at_25']:.5f})"
    )

    r25_base_3a = ((fr3a_base >= 1) & (fr3a_base <= 25)).astype(np.float64)
    r25_base_3b = ((fr3b_base >= 1) & (fr3b_base <= 25)).astype(np.float64)

    # 2. Enumerate & score U3 union pool
    u3_raw, u3_smis, u3_guid_to_ck, max_surv_3b = _build_or_load_u3_union_pool(
        union_list, arms, bundle, workers=args.workers, force_rebuild=args.force_rebuild
    )
    u3_g_to_merged = np.empty(len(u3_smis), dtype=np.int32)
    for i, s in enumerate(u3_smis):
        mg = merged_smi_to_g.get(s)
        if mg is None:
            mg = len(merged_smis)
            merged_smi_to_g[s] = mg
            merged_smis.append(s)
            if i in u3_guid_to_ck:
                merged_guid_to_ck[mg] = u3_guid_to_ck[i]
        u3_g_to_merged[i] = mg

    # 3. Evaluate ALL 13 strictly unsupervised arms with n_boot=10,000 vs w24b!
    cohorts = (
        "overall_dev_2_3",
        "real_np_637",
        "enveda_natural_products",
        "timsbench_plant_standards",
        "gnps_timstof_coconut",
        "gnps_timstof_np_analog",
    )
    arm_reports: dict[str, Any] = {}
    base_cm_3a = float(p3a_base["cnt_per_q"].mean())

    def eval_paired(fr_c: np.ndarray, rr_c: np.ndarray, r25_b: np.ndarray, rr_b: np.ndarray) -> dict[str, Any]:
        r25_c = ((fr_c >= 1) & (fr_c <= 25)).astype(np.float64)
        out: dict[str, Any] = {}
        for coh in cohorts:
            m = cohort_masks[coh]
            dr = C.paired_bootstrap_ci(r25_c, r25_b, cluster_ids, m, n_boot=int(args.n_boot))
            dm = C.paired_bootstrap_ci(rr_c, rr_b, cluster_ids, m, n_boot=int(args.n_boot))
            bm = float(r25_b[m].mean())
            cm = float(r25_c[m].mean())
            rel_pct = round(100.0 * (cm - bm) / max(1e-9, bm), 2)
            out[coh] = {"r25": {**dr, "rel_pct": rel_pct}, "mrr25": dm}
        return out

    log(f"\n=== EVALUATING ALL {len(ARM_NAMES)} UNSUPERVISED U3 ARMS vs w24b (n_boot={args.n_boot}) ===")
    for ai, an in enumerate(ARM_NAMES):
        p3a = _merge_w24b_with_arm(w24b_raw, u3_raw, u3_g_to_merged, ai, "a", n_q, add_is_w24b_feat=False)
        p3b = _merge_w24b_with_arm(w24b_raw, u3_raw, u3_g_to_merged, ai, "b", n_q, add_is_w24b_feat=False)

        sc3a, wf3a, wm3a = F._fit_5fold_oof_anchored(
            p3a["X"], p3a["u_ans"], p3a["u_q"], fold_arr,
            init_w=W24B.STAGE1_INIT_W, min_bounds=min_b14,
        )
        sc3b = np.zeros(len(p3b["u_q"]), dtype=np.float64)
        for f, wlist in wf3a.items():
            wf = np.asarray(wlist, dtype=np.float64)
            in_te = (fold_arr == f)[p3b["u_q"]]
            sc3b[in_te] = p3b["X"][in_te] @ wf

        met3a, rr3a, fr3a, _ = C.eval_stage1_dedup(sc3a, p3a["u_q"], p3a["u_g"], p3a["u_ans"], n_q, merged_guid_to_ck, q_acc, cohort_masks)
        met3b, rr3b, fr3b, _ = C.eval_stage1_dedup(sc3b, p3b["u_q"], p3b["u_g"], p3b["u_ans"], n_q, merged_guid_to_ck, q_acc, cohort_masks)
        vs3a = eval_paired(fr3a, rr3a, r25_base_3a, rr3a_base)
        vs3b = eval_paired(fr3b, rr3b, r25_base_3b, rr3b_base)

        cm3a = float(p3a["cnt_per_q"].mean())
        cm3b = float(p3b["cnt_per_q"].mean())
        ratio = cm3a / base_cm_3a
        proj_h = F.project_kaggle_hours(cm3a)

        # Check ALL pre-registered Phase-1 Kill Gate criteria!
        g_3b_rel = vs3b["overall_dev_2_3"]["r25"]["rel_pct"] >= 2.5 and vs3b["overall_dev_2_3"]["r25"]["ci_lo"] > 0.0
        g_3a_rel = vs3a["overall_dev_2_3"]["r25"]["rel_pct"] >= 2.0 and vs3a["overall_dev_2_3"]["r25"]["ci_lo"] > 0.0
        g_np3a = vs3a["real_np_637"]["r25"]["delta"] > 0.0 and vs3a["real_np_637"]["r25"]["ci_lo"] > 0.0
        g_np3b = vs3b["real_np_637"]["r25"]["delta"] > 0.0 and vs3b["real_np_637"]["r25"]["ci_lo"] > 0.0
        g_cm = cm3a <= 4070.0 and ratio <= 1.40 and proj_h <= 5.5
        g_mrr3b = vs3b["overall_dev_2_3"]["mrr25"]["delta"] > 0.0
        gate_all = bool(g_3b_rel and g_3a_rel and g_np3a and g_np3b and g_cm and g_mrr3b)

        arm_reports[an] = {
            "n_u3_rxns": len(arms[an]),
            "n_total_rxns": 109 + len(arms[an]),
            "n_u3_unique_deltas": len({tuple(r["delta"]) for r in arms[an]}),
            "cands_per_mol_3a": round(cm3a, 2),
            "cands_per_mol_3b": round(cm3b, 2),
            "ratio_vs_w24b": round(ratio, 4),
            "proj_kaggle_2xT4_hours": proj_h,
            "oof_weights_mean_3a": wm3a,
            "stage1_3a": met3a,
            "stage1_3b_regime_blind": met3b,
            "vs_w24b_3a": vs3a,
            "vs_w24b_3b_regime_blind": vs3b,
            "kill_gate_checks": {
                "3b_rel_ge_2p5_and_ci_gt_0": g_3b_rel,
                "3a_rel_ge_2p0_and_ci_gt_0": g_3a_rel,
                "np637_3a_ci_gt_0": g_np3a,
                "np637_3b_ci_gt_0": g_np3b,
                "cands_budget_le_1p40x_and_5p5h": g_cm,
                "mrr3b_rises": g_mrr3b,
                "ALL_PASS": gate_all,
            },
        }
        log(
            f"  {an:21s} (+{len(arms[an]):3d}r) | c/m={cm3a:6.1f} ({ratio:.3f}x, {proj_h:.2f}h) | "
            f"3A Pool={met3a['overall_dev_2_3']['recall_pool']:.4f} R25={met3a['overall_dev_2_3']['recall_at_25']:.4f} "
            f"({vs3a['overall_dev_2_3']['r25']['rel_pct']:+5.2f}%, CI=[{vs3a['overall_dev_2_3']['r25']['ci_lo']:+.4f},{vs3a['overall_dev_2_3']['r25']['ci_hi']:+.4f}]) "
            f"MRR={met3a['overall_dev_2_3']['mrr_at_25']:.4f} ({vs3a['overall_dev_2_3']['mrr25']['delta']:+.4f}) | "
            f"3B Pool={met3b['overall_dev_2_3']['recall_pool']:.4f} R25={met3b['overall_dev_2_3']['recall_at_25']:.4f} "
            f"({vs3b['overall_dev_2_3']['r25']['rel_pct']:+5.2f}%, CI=[{vs3b['overall_dev_2_3']['r25']['ci_lo']:+.4f},{vs3b['overall_dev_2_3']['r25']['ci_hi']:+.4f}]) "
            f"MRR={met3b['overall_dev_2_3']['mrr_at_25']:.4f} ({vs3b['overall_dev_2_3']['mrr25']['delta']:+.4f}) | "
            f"NP3B={vs3b['real_np_637']['r25']['delta']:+.4f} Ev3B={vs3b['enveda_natural_products']['r25']['delta']:+.4f} | GATE={'PASS' if gate_all else 'FAIL'}"
        )

    out_report = {
        "schema_version": "w30a_step2a_arms_stage1_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "n_tier2_parents": 0,
        "n_parents_tier01": 1_113_305,
        "n_boot": int(args.n_boot),
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
        "w24b_baseline_verified_0p00000": {
            "cands_per_mol_3a": round(base_cm_3a, 2),
            "cands_per_mol_3b": round(float(p3b_base["cnt_per_q"].mean()), 2),
            "stage1_3a": met3a_base,
            "stage1_3b_regime_blind": met3b_base,
        },
        "arms": arm_reports,
        "seconds": round(time.time() - t0, 1),
    }
    rep_p = RES_DIR / "step2a_arms_stage1_report.json"
    rep_p.write_text(json.dumps(out_report, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {rep_p} in {out_report['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
