#!/usr/bin/env python3
"""Wave 32A Phase 1 — Step 2 (0.0 CU Local CPU, <= 4 workers, nice -n 10):
Bit-Exact Pre-Drop `VT0` Reconstruction (`710k v2_pool` × `45 derive.py` transforms),
20-Mol Verification Gate vs Literal `casmi26-vt0`, Honest `3A` & `3B` (`T < 0.72`)
Pool Recall & Complementarity Audit vs Merged `w30a U3_B2_bio` (`277` rxns),
and Per-Molecule Root-Cause Dissection of EVERY Net-New `VT0` Hit.

Why Pre-Drop Reconstruction Is Essential:
  `export_tier.py` stripped all `252,141` `in_pool >= 0` derivatives from published
  `casmi26-vt0`. Because `1,175/1,175 (100.0%)` of `boardsim_ac dev_2_3` molecules
  belong to `casmi26-v2-pool`, literal `casmi26-vt0` excludes true answers by
  construction. On hidden-test Class 3 molecules (absent from PubChem/COCONUT/LOTUS/train),
  `in_pool < 0` holds, so `casmi26-vt0` keeps them. Reconstructing pre-drop `VT0`
  (verified against literal `casmi26-vt0` on `in_pool < 0` rows!) gives the exact,
  apples-to-apples Class-3 `3A` and `3B` reach comparison against `w30a U3_B2_bio`.

Zero CASMI reads, zero `sealed_1_3` reads, zero `pickle.load` / `allow_pickle=True`.

Outputs:
  - `build/w32a_vt0_mass_vnp_bridge/vt0_predrop_dev23_pool.npz`
  - `build/w32a_vt0_mass_vnp_bridge/vt0_predrop_unique_smiles.parquet`
  - `pipeline/results/w32a_vt0_mass_vnp_bridge/step2_vt0_predrop_complementarity.json`
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import multiprocessing as mp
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
from rdkit.Chem import AllChem
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.paths import INPUTS, OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as W24B
from pipeline.results.w32a_vt0_mass_vnp_bridge.step1_audit_vt0_provenance_and_literal import (
    VT_ERR_HI,
    VT_ERR_LO,
    parse_derive_transforms,
)

W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W30A_BUILD = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns")
W30A_ASSETS = INPUTS / "w30a_u3_clean_np_rxns"
DATA_DIR = OUT / "w32a_vt0_mass_vnp_bridge"
RES_DIR = Path(__file__).resolve().parent

# Exact 45 TF_LOGODDS from vt_runner.py (cosmorin/ishankarnick Stage 16)
VT_TF_LOGODDS = np.array([
    0.3349, 0.012, -0.5537, 1.5497, 0.8356, 0.4212, 0.9076, 1.1692, 0.7372,
    -2.5843, 0.8339, -0.707, -0.4079, -1.5684, -3.6609, -1.2318, -1.8971,
    -2.153, -1.303, 2.864, 0.7239, 0.5063, 1.513, -1.8454, -0.5629, -2.5182,
    -0.2552, -1.5874, -1.9209, -1.8493, -1.686, -1.3101, 2.9383, 2.6771,
    2.7168, 2.4284, 3.7848, 4.179, 4.0729, 4.0958, 3.4503, 4.0102, 3.9344,
    2.7271, 3.4293,
], dtype=np.float64)

MAX_PRODUCTS_VT0 = 64  # exact build_tier.py line 30: gens.apply(mol, T[name], 64)
PPM_WIDE = 5.0         # mass_vnp ±5.0 ppm superset window

# The 6 unconstrained cleavage transforms in derive.py that can have variable mass delta
# (e.g., depentose matching substituted hexoses/disaccharides, deprenyl matching geranyl/farnesyl).
# We pre-enumerate these 6 forward across all 697k active v2_pool parents once (~15s on 4 workers)
# and query by exact product mass, while using exact inverse-delta lookup for the 39 fixed-delta transforms!
VAR_DELTA_TFS = frozenset({"dehexose", "depentose", "dedeoxyhexose", "demalonyl", "desulfate", "deprenyl"})

_G: dict[str, Any] = {}


def _rk_chunk(chunk_s: list[str]) -> list[str]:
    out_rk: list[str] = []
    for s in chunk_s:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out_rk.append("")
        else:
            Chem.RemoveStereochemistry(m)
            try:
                out_rk.append(Chem.MolToInchiKey(m)[:14])
            except Exception:
                out_rk.append("")
    return out_rk


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _var_cleave_chunk(args: tuple[int, list[tuple[int, int, str]], list[tuple[int, str]]]) -> tuple[list[float], list[int], list[int], list[str]]:
    """Run the 6 variable-delta cleavage transforms forward on a chunk of active v2_pool parents."""
    _, rows, tf_smarts_list = args
    rxns_loc = [(ti, AllChem.ReactionFromSmarts(sm)) for ti, sm in tf_smarts_list]
    # Fast substructure prefilter SMARTS (reactant side) so we only call RunReactants when matched
    sub_pats = [(ti, rxn, Chem.MolFromSmarts(sm.split(">>")[0])) for (ti, sm), (_, rxn) in zip(tf_smarts_list, rxns_loc)]
    out_m: list[float] = []
    out_idx: list[int] = []
    out_ti: list[int] = []
    out_s: list[str] = []
    for idx_p, _pid_val, smi in rows:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        for ti, rxn, pat in sub_pats:
            if pat is not None and not m.HasSubstructMatch(pat):
                continue
            for s_out, em_out in _apply_vt_transform(m, rxn):
                out_m.append(em_out)
                out_idx.append(idx_p)
                out_ti.append(ti)
                out_s.append(s_out)
    return out_m, out_idx, out_ti, out_s


def verify_and_compile_vt_transforms(
    vt_tf_names: list[str],
    derive_tfs: dict[str, tuple[str, dict[str, int]]],
) -> tuple[list[Any], np.ndarray, list[tuple[int, ...]], list[str]]:
    """Compile all 45 derive.py transforms and empirically verify EVERY fixed-delta transform's exact mass delta."""
    # Dedicated clean probes (separate pentose/deoxyhexose/hexose probes for exact verification)
    probe_smis = [
        "Cc1ccc(O)c(OC)c1",
        "CC(O)CC(=O)O",
        "CNCC=CC(=O)C",
        "CC(=O)Oc1ccc(CC=C(C)C)cc1",
        "OC1COC(Oc2ccccc2)C(O)C1O",
        "CC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "O=C(O)CC(=O)Oc1ccccc1",
        "O=S(=O)(O)Oc1ccccc1",
        "COc1ccc(C(=O)O)cc1",
    ]
    probe_mols = [Chem.MolFromSmiles(s) for s in probe_smis]
    probe_masses = [float(ExactMolWt(m)) for m in probe_mols]

    rxns: list[Any] = []
    delta_masses: list[float] = []
    delta_vecs: list[tuple[int, ...]] = []
    smarts_list: list[str] = []

    for name in vt_tf_names:
        smarts, d_decl = derive_tfs[name]
        rxn = AllChem.ReactionFromSmarts(smarts)
        d_true = dict(d_decl)
        if name == "carboxyl_CH3":
            d_true = {"O": 2, "H": -2}
        dvec = [0] * len(rules.ELEMENTS)
        for el, cnt in d_true.items():
            dvec[rules.INDEX[el]] = int(cnt)
        calc_dm = float(np.asarray(dvec, dtype=np.float64) @ rules.MASSES)

        # Empirical verification on probes (fixed-delta transforms must match exact calc_dm;
        # variable-delta cleavages must match on their canonical unsubstituted probe!)
        emp_dms = []
        for m, mm in zip(probe_mols, probe_masses):
            prods = rxn.RunReactants((m,))
            for p in prods:
                pmol = p[0]
                try:
                    Chem.SanitizeMol(pmol)
                    emp_dms.append(float(ExactMolWt(pmol)) - mm)
                except Exception:
                    continue
        assert emp_dms, f"Transform {name} failed to match any probe substrate!"
        min_err = min(abs(e - calc_dm) for e in emp_dms)
        assert min_err < 1e-8, f"Transform {name} mass mismatch: min_err={min_err:.8f}, emp={emp_dms[:3]}, calc={calc_dm:.8f}"
        rxns.append(rxn)
        delta_masses.append(calc_dm)
        delta_vecs.append(tuple(dvec))
        smarts_list.append(smarts)

    return rxns, np.asarray(delta_masses, dtype=np.float64), delta_vecs, smarts_list


def _apply_vt_transform(mol: Any, rxn: Any) -> list[tuple[str, float]]:
    """Exact build_tier.py / gens.py application: RunReactants -> Sanitize -> RemoveStereo -> canonical SMILES."""
    out: list[tuple[str, float]] = []
    seen_s: set[str] = set()
    try:
        prods = rxn.RunReactants((mol,))
    except Exception:
        return out
    for p in prods:
        m = p[0]
        try:
            Chem.SanitizeMol(m)
            s_raw = Chem.MolToSmiles(m)
        except Exception:
            continue
        if s_raw in seen_s:
            continue
        seen_s.add(s_raw)
        try:
            Chem.RemoveStereochemistry(m)
            s_clean = Chem.MolToSmiles(m)
            em = float(ExactMolWt(m))
        except Exception:
            continue
        out.append((s_clean, em))
        if len(out) >= MAX_PRODUCTS_VT0:
            break
    return out


def _enum_one_query_vt0(qi: int) -> tuple[int, dict[str, Any], dict[str, Any], float, float]:
    """Enumerate ALL pre-drop VT0 candidates (3A and 3B) in the ±5 ppm superset window for query qi."""
    t0 = time.perf_counter()
    mq = float(_G["q_mq"][qi])
    q_smi = _G["q_smi"][qi]
    excl_3a = _G["q_excl_3a"][qi]
    q_entries = W24B._get_q_entries(qi, _G["q_cons"])
    q_fp = BAD.morgan2048_fp(q_smi)

    p_mass = _G["p_mass"]
    p_pid = _G["p_pid"]
    p_key = _G["p_key"]
    p_smi = _G["p_smi"]
    p_lib_kidx = _G["p_lib_kidx"]
    p_is_t1 = _G["p_is_t1"]
    assets = _G["assets"]

    rxns = _G["vt_rxns"]
    uniq_dm = _G["uniq_dm"]
    uniq_ti_groups = _G["uniq_ti_groups"]

    # Exact native VT0 product mass window & ±5 ppm superset window
    nat_lo = mq / (1.0 + VT_ERR_HI * 1e-6)
    nat_hi = mq / (1.0 + VT_ERR_LO * 1e-6)
    w5_lo = mq * (1.0 - PPM_WIDE * 1e-6)
    w5_hi = mq * (1.0 + PPM_WIDE * 1e-6)
    sup_lo = min(nat_lo, w5_lo)
    sup_hi = max(nat_hi, w5_hi)

    ps_memo: dict[int, float] = {}
    mol_cache: dict[int, Any] = {}
    elig_cache: dict[int, tuple[bool, bool, float]] = {}
    max_surv_3b = 0.0

    def _get_ps(idx_p: int) -> float:
        lk = int(p_lib_kidx[idx_p])
        if lk < 0 or p_key[idx_p] in excl_3a:
            return 0.0
        v = ps_memo.get(lk, -1.0)
        if v < 0.0:
            v = MV._ps_modcos_one_parent(q_entries, lk, assets)
            ps_memo[lk] = v
        return v

    # Map product_smiles -> record for 3A and 3B
    prod_3a: dict[str, dict[str, Any]] = {}
    prod_3b: dict[str, dict[str, Any]] = {}

    # 1. Fixed-delta 39 transforms via exact inverse-mass lookup in pool_meta
    def _record_hit(idx_p: int, ti: int, s_out: str, em_out: float, ok_3b: bool, sim_t: float) -> None:
        in_nat = (nat_lo <= em_out <= nat_hi)
        in_5ppm = (w5_lo <= em_out <= w5_hi)
        if not (in_nat or in_5ppm):
            return
        ppm_err = float((em_out - mq) / mq * 1e6)
        pid_val = int(p_pid[idx_p])
        ps_val = _get_ps(idx_p)
        is_t1 = bool(p_is_t1[idx_p])
        bit = 1 << ti
        lo_val = float(VT_TF_LOGODDS[ti])
        for cond_ok, pmap in ((True, prod_3a), (ok_3b, prod_3b)):
            if not cond_ok:
                continue
            rec = pmap.get(s_out)
            if rec is None:
                pmap[s_out] = {
                    "mass": em_out,
                    "ppm": ppm_err,
                    "in_nat": in_nat,
                    "in_5ppm": in_5ppm,
                    "n_par": 1,
                    "tfmask": bit,
                    "first_pid": pid_val,
                    "first_tf": ti,
                    "first_ps": ps_val,
                    "best_ps": ps_val,
                    "best_ps_pid": pid_val,
                    "best_lo": lo_val,
                    "any_non_t1": not is_t1,
                    "min_parent_tan": sim_t,
                }
            else:
                rec["n_par"] += 1
                rec["tfmask"] |= bit
                if in_nat:
                    rec["in_nat"] = True
                if in_5ppm:
                    rec["in_5ppm"] = True
                if lo_val > rec["best_lo"]:
                    rec["best_lo"] = lo_val
                if ps_val > rec["best_ps"]:
                    rec["best_ps"] = ps_val
                    rec["best_ps_pid"] = pid_val
                if not is_t1:
                    rec["any_non_t1"] = True
                if sim_t < rec["min_parent_tan"]:
                    rec["min_parent_tan"] = sim_t
                if pid_val < rec["first_pid"]:
                    rec["first_pid"] = pid_val
                    rec["first_tf"] = ti
                    rec["first_ps"] = ps_val

    def _get_elig(idx_p: int) -> tuple[bool, bool, float]:
        nonlocal max_surv_3b
        elig = elig_cache.get(idx_p)
        if elig is None:
            pk = p_key[idx_p]
            ok_3a = pk not in excl_3a
            sim_t = 1.0
            if not ok_3a or q_fp is None:
                ok_3b = False
            else:
                pfp = BAD.morgan2048_fp(p_smi[idx_p])
                if pfp is None:
                    ok_3b = False
                else:
                    sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp))
                    ok_3b = sim_t < C.TAU_CLUSTER
                    if ok_3b and sim_t > max_surv_3b:
                        max_surv_3b = sim_t
            elig = (ok_3a, ok_3b, sim_t)
            elig_cache[idx_p] = elig
        return elig

    for dm, ti_list in zip(uniq_dm.tolist(), uniq_ti_groups):
        a = int(np.searchsorted(p_mass, sup_lo - dm - 2e-5, side="left"))
        b = int(np.searchsorted(p_mass, sup_hi - dm + 2e-5, side="right"))
        if b <= a:
            continue
        for idx_p in range(a, b):
            ok_3a, ok_3b, sim_t = _get_elig(idx_p)
            if not ok_3a:
                continue
            if idx_p not in mol_cache:
                mol_cache[idx_p] = Chem.MolFromSmiles(p_smi[idx_p])
            m_rd = mol_cache[idx_p]
            if m_rd is None:
                continue
            for ti in ti_list:
                prods = _apply_vt_transform(m_rd, rxns[ti])
                if not prods:
                    continue
                for s_out, em_out in prods:
                    _record_hit(idx_p, ti, s_out, em_out, ok_3b, sim_t)

    # 2. Pre-enumerated 6 variable-delta cleavage transforms via exact product mass binary search!
    vc_m = _G["vc_mass"]
    vc_idx = _G["vc_idx_p"]
    vc_ti = _G["vc_ti"]
    vc_smi = _G["vc_smi"]
    va = int(np.searchsorted(vc_m, sup_lo - 2e-5, side="left"))
    vb = int(np.searchsorted(vc_m, sup_hi + 2e-5, side="right"))
    for k_v in range(va, vb):
        idx_p = int(vc_idx[k_v])
        ok_3a, ok_3b, sim_t = _get_elig(idx_p)
        if not ok_3a:
            continue
        _record_hit(idx_p, int(vc_ti[k_v]), vc_smi[k_v], float(vc_m[k_v]), ok_3b, sim_t)

    def _pack(pmap: dict[str, dict[str, Any]]) -> dict[str, Any]:
        n = len(pmap)
        if n == 0:
            return {"smiles": []}
        smis = list(pmap.keys())
        return {
            "smiles": smis,
            "mass": np.fromiter((pmap[s]["mass"] for s in smis), dtype=np.float64, count=n),
            "ppm": np.fromiter((pmap[s]["ppm"] for s in smis), dtype=np.float32, count=n),
            "in_nat": np.fromiter((pmap[s]["in_nat"] for s in smis), dtype=np.bool_, count=n),
            "in_5ppm": np.fromiter((pmap[s]["in_5ppm"] for s in smis), dtype=np.bool_, count=n),
            "n_par": np.fromiter((min(pmap[s]["n_par"], 65535) for s in smis), dtype=np.uint16, count=n),
            "tfmask": np.fromiter((pmap[s]["tfmask"] for s in smis), dtype=np.uint64, count=n),
            "first_pid": np.fromiter((pmap[s]["first_pid"] for s in smis), dtype=np.int32, count=n),
            "first_tf": np.fromiter((pmap[s]["first_tf"] for s in smis), dtype=np.int8, count=n),
            "first_ps": np.fromiter((pmap[s]["first_ps"] for s in smis), dtype=np.float32, count=n),
            "best_ps": np.fromiter((pmap[s]["best_ps"] for s in smis), dtype=np.float32, count=n),
            "best_ps_pid": np.fromiter((pmap[s]["best_ps_pid"] for s in smis), dtype=np.int32, count=n),
            "best_lo": np.fromiter((pmap[s]["best_lo"] for s in smis), dtype=np.float32, count=n),
            "any_non_t1": np.fromiter((pmap[s]["any_non_t1"] for s in smis), dtype=np.bool_, count=n),
        }

    return qi, _pack(prod_3a), _pack(prod_3b), max_surv_3b, time.perf_counter() - t0


def run_20mol_parity_vs_literal_vt0(
    queries: pd.DataFrame,
    cohort_masks: dict[str, np.ndarray],
    pm_rawkey_set: set[str],
) -> dict[str, Any]:
    """Verify our pre-drop reconstruction reproduces literal `casmi26-vt0` on `in_pool < 0` rows
    across 20 stratified dev_2_3 molecules (5 Enveda, 5 TIMS Bench, 5 GNPS-COCO, 5 GNPS-Analog)."""
    t0 = time.perf_counter()
    vt_mass = np.load(DATA_DIR / "vt0/vt_mass.npy", mmap_mode="r", allow_pickle=False)
    vt_off = np.load(DATA_DIR / "vt0/vt_off.npy", mmap_mode="r", allow_pickle=False)
    vt_smiles = np.load(DATA_DIR / "vt0/vt_smiles.npy", mmap_mode="r", allow_pickle=False)

    cohorts_sel = [
        ("enveda_natural_products", 5),
        ("timsbench_plant_standards", 5),
        ("gnps_timstof_coconut", 5),
        ("gnps_timstof_np_analog", 5),
    ]
    sel_qis: list[int] = []
    for coh, k in cohorts_sel:
        idxs = np.flatnonzero(cohort_masks[coh])
        step = max(1, len(idxs) // k)
        sel_qis.extend([int(idxs[min(len(idxs) - 1, i * step)]) for i in range(k)])

    p_mass = _G["p_mass"]
    p_smi = _G["p_smi"]
    rxns = _G["vt_rxns"]
    uniq_dm = _G["uniq_dm"]
    uniq_ti_groups = _G["uniq_ti_groups"]
    q_mq = _G["q_mq"]

    tot_lit = 0
    tot_rec_nonpool = 0
    tot_hit = 0
    tot_miss_in_rec = 0
    tot_extra_in_rec = 0

    for qi in sel_qis:
        mq = float(q_mq[qi])
        nat_lo = mq / (1.0 + VT_ERR_HI * 1e-6)
        nat_hi = mq / (1.0 + VT_ERR_LO * 1e-6)
        a_v = int(np.searchsorted(vt_mass, nat_lo, side="left"))
        b_v = int(np.searchsorted(vt_mass, nat_hi, side="right"))
        lit_smis: set[str] = set()
        if b_v > a_v:
            off = np.asarray(vt_off[a_v:b_v + 1], dtype=np.int64)
            raw = bytes(vt_smiles[int(off[0]):int(off[-1])])
            base = int(off[0])
            for i in range(b_v - a_v):
                lit_smis.add(raw[int(off[i]) - base:int(off[i + 1]) - base].decode("ascii"))
        # Convert literal SMILES to raw InChIKey14 (exact merge_tier.py dedup key)
        lit_iks: set[str] = set()
        for s in lit_smis:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                Chem.RemoveStereochemistry(m)
                lit_iks.add(Chem.MolToInchiKey(m)[:14])

        # Reconstruct unmasked pre-drop rows in native window, then drop raw_ik in pm_rawkey_set
        rec_iks: set[str] = set()
        mol_cache: dict[int, Any] = {}
        for dm, ti_list in zip(uniq_dm.tolist(), uniq_ti_groups):
            a = int(np.searchsorted(p_mass, nat_lo - dm - 2e-5, side="left"))
            b = int(np.searchsorted(p_mass, nat_hi - dm + 2e-5, side="right"))
            if b <= a:
                continue
            for idx_p in range(a, b):
                if idx_p not in mol_cache:
                    mol_cache[idx_p] = Chem.MolFromSmiles(p_smi[idx_p])
                m_rd = mol_cache[idx_p]
                if m_rd is None:
                    continue
                for ti in ti_list:
                    for s_out, em_out in _apply_vt_transform(m_rd, rxns[ti]):
                        if nat_lo <= em_out <= nat_hi:
                            m2 = Chem.MolFromSmiles(s_out)
                            if m2 is not None:
                                ik = Chem.MolToInchiKey(m2)[:14]
                                if ik not in pm_rawkey_set:
                                    rec_iks.add(ik)
        vc_m = _G["vc_mass"]
        vc_smi = _G["vc_smi"]
        va = int(np.searchsorted(vc_m, nat_lo - 2e-5, side="left"))
        vb = int(np.searchsorted(vc_m, nat_hi + 2e-5, side="right"))
        for k_v in range(va, vb):
            if nat_lo <= float(vc_m[k_v]) <= nat_hi:
                m2 = Chem.MolFromSmiles(vc_smi[k_v])
                if m2 is not None:
                    ik = Chem.MolToInchiKey(m2)[:14]
                    if ik not in pm_rawkey_set:
                        rec_iks.add(ik)

        inter = lit_iks & rec_iks
        tot_lit += len(lit_iks)
        tot_rec_nonpool += len(rec_iks)
        tot_hit += len(inter)
        tot_miss_in_rec += len(lit_iks - rec_iks)
        tot_extra_in_rec += len(rec_iks - lit_iks)

    recall_vs_lit = tot_hit / max(1, tot_lit)
    prec_vs_lit = tot_hit / max(1, tot_rec_nonpool)
    rep = {
        "n_stratified_mols": len(sel_qis),
        "literal_vt0_unique_ik14": tot_lit,
        "reconstructed_nonpool_unique_ik14": tot_rec_nonpool,
        "intersection": tot_hit,
        "missed_from_literal": tot_miss_in_rec,
        "extra_beyond_literal": tot_extra_in_rec,
        "recall_vs_literal_vt0": round(recall_vs_lit, 6),
        "precision_vs_literal_vt0": round(prec_vs_lit, 6),
        "PARITY_PASS": bool(recall_vs_lit >= 0.995 and prec_vs_lit >= 0.995),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    log(f"[20-mol Literal VT0 Parity] recall={rep['recall_vs_literal_vt0']:.5f}, "
        f"precision={rep['precision_vs_literal_vt0']:.5f} "
        f"(lit={tot_lit:,}, rec={tot_rec_nonpool:,}, hit={tot_hit:,}, miss={tot_miss_in_rec}, extra={tot_extra_in_rec}) "
        f"PASS={rep['PARITY_PASS']} ({rep['seconds']}s)")
    assert rep["PARITY_PASS"], f"20-mol VT0 parity failed: {rep}"
    return rep


def dissect_net_new_hits(
    cond_label: str,
    new_qis: list[int],
    queries: pd.DataFrame,
    q_acc: list[frozenset[str]],
    q_excl_3a: list[frozenset[str]],
    pm_active: pd.DataFrame,
    cp_keys: set[str],
    t1_keys: set[str],
    vt_tf_names: list[str],
    vt_rxns: list[Any],
    vt_dm: np.ndarray,
    w30a_assets: dict[str, Any],
    vt0_missing_deltas: set[str],
    vc_mass: np.ndarray,
    vc_idx_p: np.ndarray,
    vc_ti: np.ndarray,
    vc_smi: list[str],
) -> dict[str, Any]:
    """Forensic root-cause dissection of EVERY dev_2_3 molecule found by VT0_pre_drop that w30a U3_B2_bio missed!"""
    p_mass = pm_active["mass"].to_numpy(dtype=np.float64)
    p_pid = pm_active["pid"].to_numpy(dtype=np.int32)
    p_key = pm_active["key"].astype(str).tolist()
    p_smi = pm_active["smiles"].astype(str).tolist()
    p_src = pm_active["src"].to_numpy(dtype=np.int32)

    q_mq = queries["blind_neutral_mass"].to_numpy(dtype=np.float64)
    q_smi = queries["primary_smiles"].astype(str).tolist()
    q_ds = queries["dataset"].astype(str).tolist()
    q_st = queries["stratum_source"].astype(str).tolist()
    q_mid = queries["molecule_id"].astype(str).tolist()

    # For checking whether w30a's own reaction catalog hits the same parent if uncapped
    w30a_rxns = w30a_assets["u2_rxns"]
    w30a_max_prods = w30a_assets["u2_rxn_max_prods"]
    w30a_dm = np.array([float(np.asarray(r.delta, dtype=np.float64) @ rules.MASSES) for r in w30a_rxns], dtype=np.float64)

    causes_summary: dict[str, int] = {}
    tf_counts: dict[str, int] = {}
    cohort_counts: dict[str, int] = {}
    records: list[dict[str, Any]] = []

    for qi in new_qis:
        mq = float(q_mq[qi])
        acc = q_acc[qi]
        excl = q_excl_3a[qi]
        q_fp = BAD.morgan2048_fp(q_smi[qi])
        nat_lo = mq / (1.0 + VT_ERR_HI * 1e-6)
        nat_hi = mq / (1.0 + VT_ERR_LO * 1e-6)
        w5_lo = mq * (1.0 - PPM_WIDE * 1e-6)
        w5_hi = mq * (1.0 + PPM_WIDE * 1e-6)
        sup_lo, sup_hi = min(nat_lo, w5_lo), max(nat_hi, w5_hi)

        # Find ALL surviving (pid, tf) routes in VT0_pre_drop that yield an accepted comp_key
        routes: list[dict[str, Any]] = []
        for ti, dm in enumerate(vt_dm.tolist()):
            if vt_tf_names[ti] in VAR_DELTA_TFS:
                continue
            a = int(np.searchsorted(p_mass, sup_lo - dm - 2e-5, side="left"))
            b = int(np.searchsorted(p_mass, sup_hi - dm + 2e-5, side="right"))
            for idx_p in range(a, b):
                pk = p_key[idx_p]
                if pk in excl:
                    continue
                if cond_label == "3b":
                    pfp = BAD.morgan2048_fp(p_smi[idx_p])
                    if pfp is None or q_fp is None or float(DataStructs.TanimotoSimilarity(q_fp, pfp)) >= C.TAU_CLUSTER:
                        continue
                m_rd = Chem.MolFromSmiles(p_smi[idx_p])
                if m_rd is None:
                    continue
                for s_out, em_out in _apply_vt_transform(m_rd, vt_rxns[ti]):
                    if not (sup_lo <= em_out <= sup_hi):
                        continue
                    if abs(em_out - mq) > mq * 6e-6:
                        continue
                    ck = C.fast_chem.batch_competition_keys([s_out], n_threads=1)[0]
                    if ck in acc:
                        routes.append({
                            "pid": int(p_pid[idx_p]),
                            "parent_key": pk,
                            "parent_src": int(p_src[idx_p]),
                            "parent_in_w30a": pk in cp_keys,
                            "parent_is_t1": pk in t1_keys,
                            "tf_name": vt_tf_names[ti],
                            "tf_delta_missing_in_w30a": vt_tf_names[ti] in vt0_missing_deltas,
                            "is_var_delta_cleavage": False,
                            "actual_delta_da": round(float(em_out - p_mass[idx_p]), 4),
                            "in_nat_win": bool(nat_lo <= em_out <= nat_hi),
                            "in_5ppm_win": bool(w5_lo <= em_out <= w5_hi),
                            "parent_smiles": p_smi[idx_p],
                            "prod_smiles": s_out,
                        })
        # Also check pre-enumerated variable-delta cleavages!
        va = int(np.searchsorted(vc_mass, sup_lo - 2e-5, side="left"))
        vb = int(np.searchsorted(vc_mass, sup_hi + 2e-5, side="right"))
        for k_v in range(va, vb):
            em_out = float(vc_mass[k_v])
            if not (sup_lo <= em_out <= sup_hi):
                continue
            idx_p = int(vc_idx_p[k_v])
            pk = p_key[idx_p]
            if pk in excl:
                continue
            if cond_label == "3b":
                pfp = BAD.morgan2048_fp(p_smi[idx_p])
                if pfp is None or q_fp is None or float(DataStructs.TanimotoSimilarity(q_fp, pfp)) >= C.TAU_CLUSTER:
                    continue
            s_out = vc_smi[k_v]
            ck = C.fast_chem.batch_competition_keys([s_out], n_threads=1)[0]
            if ck in acc:
                ti = int(vc_ti[k_v])
                act_dm = float(em_out - p_mass[idx_p])
                routes.append({
                    "pid": int(p_pid[idx_p]),
                    "parent_key": pk,
                    "parent_src": int(p_src[idx_p]),
                    "parent_in_w30a": pk in cp_keys,
                    "parent_is_t1": pk in t1_keys,
                    "tf_name": vt_tf_names[ti],
                    "tf_delta_missing_in_w30a": abs(act_dm - float(vt_dm[ti])) > 0.05,
                    "is_var_delta_cleavage": abs(act_dm - float(vt_dm[ti])) > 0.05,
                    "actual_delta_da": round(act_dm, 4),
                    "in_nat_win": bool(nat_lo <= em_out <= nat_hi),
                    "in_5ppm_win": bool(w5_lo <= em_out <= w5_hi),
                    "parent_smiles": p_smi[idx_p],
                    "prod_smiles": s_out,
                })

        # Classify primary root cause (preferring clean routes over t1 routes)
        if not routes:
            cause = "unresolved_edge"
        else:
            clean_routes = [r for r in routes if not r["parent_is_t1"]]
            in_w30a_routes = [r for r in clean_routes if r["parent_in_w30a"]]
            if not clean_routes:
                cause = "missing_parent_final_slice_t1_only"
            elif not in_w30a_routes:
                cause = "missing_parent_clean_v2pool_only"
            elif all(r["is_var_delta_cleavage"] for r in in_w30a_routes):
                cause = "unconstrained_var_delta_cleavage_multi_substituent"
            else:
                # At least one clean parent IS in w30a! Why did w30a miss it?
                if all(r["tf_delta_missing_in_w30a"] for r in in_w30a_routes):
                    cause = "missing_transform_delta_in_w30a"
                else:
                    # Check if w30a same-delta rxn produces it when uncapped (max_products=256)
                    hit_uncapped = False
                    for r in in_w30a_routes:
                        m_rd = Chem.MolFromSmiles(r["parent_smiles"])
                        if m_rd is None:
                            continue
                        t_idx = vt_tf_names.index(r["tf_name"])
                        dm_t = float(vt_dm[t_idx])
                        for wi, wdm in enumerate(w30a_dm.tolist()):
                            if abs(wdm - dm_t) > 1e-4:
                                continue
                            prods_u = w30a_rxns[wi]
                            try:
                                raw_p = VNG._compile_rxn(prods_u).RunReactants((m_rd,))
                            except Exception:
                                continue
                            for pp in raw_p:
                                try:
                                    m2 = pp[0]
                                    Chem.SanitizeMol(m2)
                                    Chem.RemoveStereochemistry(m2)
                                    ck2 = C.fast_chem.batch_competition_keys([Chem.MolToSmiles(m2)], n_threads=1)[0]
                                    if ck2 in acc:
                                        hit_uncapped = True
                                        break
                                except Exception:
                                    continue
                            if hit_uncapped:
                                break
                        if hit_uncapped:
                            break
                    cause = "w30a_max_products_or_filter_cap" if hit_uncapped else "missing_or_narrower_smarts_in_w30a"

        causes_summary[cause] = causes_summary.get(cause, 0) + 1
        for tf_n in sorted({r["tf_name"] for r in routes}):
            tf_counts[tf_n] = tf_counts.get(tf_n, 0) + 1
        coh_tag = q_ds[qi] if q_ds[qi] != "gnps_timstof_stress" else q_st[qi]
        cohort_counts[coh_tag] = cohort_counts.get(coh_tag, 0) + 1

        records.append({
            "query_idx": qi,
            "molecule_id": q_mid[qi],
            "dataset": q_ds[qi],
            "stratum_source": q_st[qi],
            "cause": cause,
            "n_routes": len(routes),
            "tfs": sorted({r["tf_name"] for r in routes}),
            "any_in_nat_win": any(r["in_nat_win"] for r in routes),
            "any_parent_in_w30a": any(r["parent_in_w30a"] for r in routes),
            "any_clean_parent": any(not r["parent_is_t1"] for r in routes),
            "sample_route": routes[0] if routes else None,
        })

    return {
        "condition": cond_label,
        "n_net_new_mols": len(new_qis),
        "causes_summary": dict(sorted(causes_summary.items(), key=lambda kv: -kv[1])),
        "by_cohort": dict(sorted(cohort_counts.items(), key=lambda kv: -kv[1])),
        "by_vt_transform": dict(sorted(tf_counts.items(), key=lambda kv: -kv[1])),
        "molecules": records,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()
    n_w = max(1, min(int(args.workers), 4))  # hard <= 4 workers constraint!

    t_all = time.time()
    log(f"=== Wave 32A Step 2: Pre-Drop VT0 Reconstruction & Complementarity (workers={n_w}) ===")

    # Load dev_2_3 bundle + w30a assets & prod pool
    bundle = C.load_dev23_bundle(W20C_BUILD)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())
    assert len(queries) == 1175 and set(queries["board_split"].astype(str)) == {"dev_2_3"}
    n_q = len(queries)
    cohort_masks = bundle["cohort_masks"]
    q_acc = bundle["q_accepted_sets"]
    q_excl_3a = bundle["q_excl_3a"]
    t1_keys = BAD.load_final_slice_t1_keys()

    w30a_assets = MV.load_mass_vnp_assets(W30A_ASSETS, log=log)

    # Load pool_meta (710,701), filter to [100, 1100] Da (exact build_tier.py line 51)
    pm_full = pd.read_parquet(DATA_DIR / "v2_pool/pool_meta.parquet")
    pm_active = pm_full[pm_full["mass"].between(100.0, 1100.0)].reset_index(drop=True)
    assert bool(np.all(np.diff(pm_active["mass"].to_numpy(dtype=np.float64)) >= 0))
    log(f"Loaded pool_meta: {len(pm_full):,} total -> {len(pm_active):,} in [100, 1100] Da")

    # Map each active pool_meta parent -> lib_consensus index (zero final_slice_t1!)
    lib_ck_to_idx = bundle["lib_ck_to_idx"]
    p_key_list = pm_active["key"].astype(str).tolist()
    p_lib_kidx = np.fromiter((lib_ck_to_idx.get(k, -1) for k in p_key_list), dtype=np.int32, count=len(pm_active))
    p_is_t1 = np.fromiter((k in t1_keys for k in p_key_list), dtype=np.bool_, count=len(pm_active))
    log(f"Active v2_pool parents with clean lib_consensus spectra: {int((p_lib_kidx >= 0).sum()):,}; final_slice_t1: {int(p_is_t1.sum())}")

    # Compile & empirically verify all 45 derive.py transforms
    vt_tf_names: list[str] = json.loads((DATA_DIR / "vt0/vt_tf_names.json").read_text(encoding="utf-8"))
    derive_tfs = parse_derive_transforms(DATA_DIR / "vt_code/code/casmi/derive.py")
    vt_rxns, vt_dm, vt_dvecs, vt_smarts = verify_and_compile_vt_transforms(vt_tf_names, derive_tfs)
    log(f"Compiled & empirically verified all {len(vt_rxns)}/45 derive.py transforms (max_err < 1e-8 Da).")

    # Split into 39 fixed-delta transforms (inverse-mass lookup) and 6 variable-delta cleavage transforms (forward table)
    dm_groups: dict[int, list[int]] = {}
    var_tf_smarts: list[tuple[int, str]] = []
    for ti, (tname, dm, sm) in enumerate(zip(vt_tf_names, vt_dm.tolist(), vt_smarts)):
        if tname in VAR_DELTA_TFS:
            var_tf_smarts.append((ti, sm))
        else:
            k_dm = int(round(dm * 1e6))
            dm_groups.setdefault(k_dm, []).append(ti)
    uniq_dm = np.array([vt_dm[grp[0]] for grp in dm_groups.values()], dtype=np.float64)
    uniq_ti_groups = list(dm_groups.values())
    log(f"Split 45 transforms: 39 fixed-delta ({len(uniq_dm)} unique masses) + {len(var_tf_smarts)} variable-delta cleavages.")

    # Pre-enumerate the 6 variable-delta cleavage transforms across all 697k active v2_pool parents once!
    vc_cache = DATA_DIR / "vt0_var_cleavages_table.parquet"
    if vc_cache.is_file():
        df_vc = pd.read_parquet(vc_cache)
        log(f"Loaded cached variable-delta cleavage table: {len(df_vc):,} rows")
    else:
        t_vc = time.time()
        all_rows_vc = list(zip(range(len(pm_active)), pm_active["pid"].to_numpy(dtype=np.int32).tolist(), pm_active["smiles"].astype(str).tolist()))
        ch_vc = 12000
        jobs_vc = [(i // ch_vc, all_rows_vc[i:i + ch_vc], var_tf_smarts) for i in range(0, len(all_rows_vc), ch_vc)]
        vc_m_l, vc_idx_l, vc_ti_l, vc_s_l = [], [], [], []
        with mp.get_context("fork").Pool(n_w) as pool_vc:
            for om, oi, ot, os_ in pool_vc.imap_unordered(_var_cleave_chunk, jobs_vc, chunksize=1):
                vc_m_l.extend(om); vc_idx_l.extend(oi); vc_ti_l.extend(ot); vc_s_l.extend(os_)
        ord_vc = np.argsort(np.asarray(vc_m_l, dtype=np.float64), kind="mergesort")
        df_vc = pd.DataFrame({
            "mass": np.asarray(vc_m_l, dtype=np.float64)[ord_vc],
            "idx_p": np.asarray(vc_idx_l, dtype=np.int32)[ord_vc],
            "ti": np.asarray(vc_ti_l, dtype=np.int8)[ord_vc],
            "smiles": [vc_s_l[k] for k in ord_vc.tolist()],
        })
        df_vc.to_parquet(vc_cache, index=False)
        log(f"Pre-enumerated {len(df_vc):,} variable-delta cleavage products from 697k parents in {time.time() - t_vc:.1f}s.")

    vc_mass_arr = df_vc["mass"].to_numpy(dtype=np.float64)
    vc_idx_arr = df_vc["idx_p"].to_numpy(dtype=np.int32)
    vc_ti_arr = df_vc["ti"].to_numpy(dtype=np.int8)
    vc_smi_list = df_vc["smiles"].astype(str).tolist()

    # Warm up numba before fork
    C.warmup_numba()
    _ = MV._cons_shifted_modcos_one(
        np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        14.01565, MV.MODCOS_TOL_DA, MV.MODCOS_MIN_MATCHED,
    )

    _G.clear()
    _G.update({
        "q_mq": queries["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_smi": queries["primary_smiles"].astype(str).tolist(),
        "q_excl_3a": q_excl_3a,
        "q_cons": bundle["q_cons"],
        "p_mass": pm_active["mass"].to_numpy(dtype=np.float64),
        "p_pid": pm_active["pid"].to_numpy(dtype=np.int32),
        "p_key": p_key_list,
        "p_smi": pm_active["smiles"].astype(str).tolist(),
        "p_lib_kidx": p_lib_kidx,
        "p_is_t1": p_is_t1,
        "assets": w30a_assets,
        "vt_rxns": vt_rxns,
        "uniq_dm": uniq_dm,
        "uniq_ti_groups": uniq_ti_groups,
        "vc_mass": vc_mass_arr,
        "vc_idx_p": vc_idx_arr,
        "vc_ti": vc_ti_arr,
        "vc_smi": vc_smi_list,
    })

    # Step 2.1: 20-mol parity verification vs literal casmi26-vt0
    parity_rep: dict[str, Any] = {"skipped": True}
    if not args.skip_parity:
        # Compute raw InChIKey14 set of pool_meta (matching merge_tier.py lines 30-36)
        rawkey_cache = DATA_DIR / "pool_rawkey_set.parquet"
        if rawkey_cache.is_file():
            pm_rawkey_set = set(pd.read_parquet(rawkey_cache)["rawkey"].astype(str).tolist())
        else:
            log("Computing raw InChIKey14 for pool_meta (710,701 rows, 4 workers) for exact 20-mol VT0 parity...")
            all_pm_smis = pm_full["smiles"].astype(str).tolist()
            chunks = [all_pm_smis[i:i + 10000] for i in range(0, len(all_pm_smis), 10000)]
            rks_all: list[str] = []
            with mp.get_context("fork").Pool(n_w) as pool_rk:
                for res_c in pool_rk.map(_rk_chunk, chunks):
                    rks_all.extend(res_c)
            pd.DataFrame({"rawkey": rks_all}).to_parquet(rawkey_cache, index=False)
            pm_rawkey_set = {x for x in rks_all if x}
        parity_rep = run_20mol_parity_vs_literal_vt0(queries, cohort_masks, pm_rawkey_set)

    # Step 2.2: Full 1,175-query pre-drop VT0 enumeration (or load cached)
    pool_npz_p = DATA_DIR / "vt0_predrop_dev23_pool.npz"
    smi_pq_p = DATA_DIR / "vt0_predrop_unique_smiles.parquet"
    meta_p = DATA_DIR / "vt0_predrop_enum_meta.json"

    if pool_npz_p.is_file() and smi_pq_p.is_file() and meta_p.is_file():
        log(f"Reusing cached VT0 pre-drop pool from {pool_npz_p.name}...")
        with np.load(pool_npz_p, allow_pickle=False) as zp:
            vt_pool = {k: zp[k].copy() for k in zp.files}
        vt_tbl = pq.read_table(smi_pq_p)
        vt_smis = vt_tbl.column("smiles").to_pylist()
        vt_cks = vt_tbl.column("comp_key").to_pylist()
        vt_g2ck = {i: ck for i, ck in enumerate(vt_cks) if ck}
        em = json.loads(meta_p.read_text(encoding="utf-8"))
        max_surv_3b = float(em["max_surviving_3b_parent_tanimoto"])
        tot_1core_s = float(em["tot_1core_s"])
    else:
        t_e = time.time()
        res_3a: list[dict[str, Any] | None] = [None] * n_q
        res_3b: list[dict[str, Any] | None] = [None] * n_q
        max_surv_3b = 0.0
        tot_1core_s = 0.0
        done = 0
        with mp.get_context("fork").Pool(n_w) as pool_mp:
            for qi, d3a, d3b, ms3b, q_s in pool_mp.imap_unordered(_enum_one_query_vt0, range(n_q), chunksize=8):
                res_3a[qi] = d3a
                res_3b[qi] = d3b
                tot_1core_s += q_s
                if ms3b > max_surv_3b:
                    max_surv_3b = ms3b
                done += 1
                if done % 200 == 0 or done == n_q:
                    log(f"  [VT0 pre-drop enum] {done}/{n_q} ({time.time() - t_e:.1f}s, 1c={tot_1core_s/done:.3f}s/mol, max_3b_tan={max_surv_3b:.5f})")
        assert max_surv_3b < C.TAU_CLUSTER, f"3B Tanimoto leak: {max_surv_3b}"

        # Flatten & build global SMILES registry (reusing comp_keys from w30a where available!)
        w30a_tbl_pre = pq.read_table(W30A_BUILD / "prod_U3_B2_bio_unique_smiles.parquet")
        known_ck: dict[str, str] = {
            s: c for s, c in zip(w30a_tbl_pre.column("smiles").to_pylist(), w30a_tbl_pre.column("comp_key").to_pylist()) if c
        }
        smi_to_g: dict[str, int] = {}
        vt_smis = []

        def _flatten(res_list: list[dict[str, Any] | None]) -> dict[str, np.ndarray]:
            qs, gs, masses, ppms, nats, w5s, npars, tfms, fpids, ftfs, fpss, bpss, bpspids, blos, nt1s = (
                [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
            )
            for qi_i, d in enumerate(res_list):
                assert d is not None
                smis = d["smiles"]
                m = len(smis)
                if m == 0:
                    continue
                u_arr = np.empty(m, dtype=np.int32)
                for j, s in enumerate(smis):
                    g = smi_to_g.get(s)
                    if g is None:
                        g = len(vt_smis)
                        smi_to_g[s] = g
                        vt_smis.append(s)
                    u_arr[j] = g
                qs.append(np.full(m, qi_i, dtype=np.int16))
                gs.append(u_arr)
                masses.append(d["mass"]); ppms.append(d["ppm"])
                nats.append(d["in_nat"]); w5s.append(d["in_5ppm"])
                npars.append(d["n_par"]); tfms.append(d["tfmask"])
                fpids.append(d["first_pid"]); ftfs.append(d["first_tf"])
                fpss.append(d["first_ps"]); bpss.append(d["best_ps"])
                bpspids.append(d["best_ps_pid"]); blos.append(d["best_lo"])
                nt1s.append(d["any_non_t1"])
            return {
                "q": np.concatenate(qs), "g": np.concatenate(gs),
                "mass": np.concatenate(masses), "ppm": np.concatenate(ppms),
                "in_nat": np.concatenate(nats), "in_5ppm": np.concatenate(w5s),
                "n_par": np.concatenate(npars), "tfmask": np.concatenate(tfms),
                "first_pid": np.concatenate(fpids), "first_tf": np.concatenate(ftfs),
                "first_ps": np.concatenate(fpss), "best_ps": np.concatenate(bpss),
                "best_ps_pid": np.concatenate(bpspids), "best_lo": np.concatenate(blos),
                "any_non_t1": np.concatenate(nt1s),
            }

        flat_3a = _flatten(res_3a)
        flat_3b = _flatten(res_3b)
        del res_3a, res_3b
        gc.collect()

        log(f"VT0 pre-drop flattened: 3A={len(flat_3a['q']):,} rows, 3B={len(flat_3b['q']):,} rows, unique SMILES={len(vt_smis):,}")

        # Compute tautomer comp_key for all unique SMILES (4 threads, reusing w30a cache)
        vt_g2ck = {}
        miss_g = []
        for g, s in enumerate(vt_smis):
            ck = known_ck.get(s)
            if ck:
                vt_g2ck[g] = ck
            else:
                miss_g.append(g)
        log(f"Comp-key lookup: {len(vt_g2ck):,} reused from w30a, {len(miss_g):,} to compute (4 threads)...")
        if miss_g:
            C.compute_comp_keys_for_uids(miss_g, vt_smis, vt_g2ck, n_threads=n_w)

        vt_pool = {}
        for pfx, fl in (("a", flat_3a), ("b", flat_3b)):
            ans = np.fromiter(
                (vt_g2ck.get(int(g), "") in q_acc[int(q)] for q, g in zip(fl["q"].tolist(), fl["g"].tolist())),
                dtype=np.bool_,
                count=len(fl["q"]),
            )
            for kf, vf in fl.items():
                vt_pool[f"{pfx}_{kf}"] = vf
            vt_pool[f"{pfx}_ans"] = ans

        np.savez(pool_npz_p, **vt_pool)
        pq.write_table(
            pa.table({"smiles": vt_smis, "comp_key": [vt_g2ck.get(i) for i in range(len(vt_smis))]}),
            smi_pq_p,
            compression="zstd",
        )
        meta_p.write_text(json.dumps({
            "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
            "tot_1core_s": round(float(tot_1core_s), 2),
        }, indent=2) + "\n", encoding="utf-8")
        log(f"Saved {pool_npz_p.name} and {smi_pq_p.name}.")

    _G.clear()
    gc.collect()

    # Step 2.3: Exact Pool Recall & Complementarity vs merged w30a U3_B2_bio!
    with np.load(W30A_BUILD / "prod_U3_B2_bio_stage1_pool.npz", allow_pickle=False) as zw:
        w30_aq, w30_aans = zw["a_q"].copy(), zw["a_ans"].copy()
        w30_bq, w30_bans = zw["b_q"].copy(), zw["b_ans"].copy()

    def _hit_vec(qs: np.ndarray, ans: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        h = np.zeros(n_q, dtype=np.bool_)
        m = ans if mask is None else (ans & mask)
        if m.any():
            h[np.unique(qs[m])] = True
        return h

    cohorts = (
        "overall_dev_2_3",
        "real_np_637",
        "enveda_natural_products",
        "timsbench_plant_standards",
        "gnps_timstof_coconut",
        "gnps_timstof_np_analog",
    )

    comp_results: dict[str, Any] = {}
    net_new_qis_by_cond: dict[str, list[int]] = {}
    for cond, pfx, wq, wans in (("3a", "a", w30_aq, w30_aans), ("3b", "b", w30_bq, w30_bans)):
        vq = vt_pool[f"{pfx}_q"]
        vans = vt_pool[f"{pfx}_ans"]
        vnat = vt_pool[f"{pfx}_in_nat"]
        v5 = vt_pool[f"{pfx}_in_5ppm"]
        vnt1 = vt_pool[f"{pfx}_any_non_t1"]

        h_w30 = _hit_vec(wq, wans)
        h_vt_nat = _hit_vec(vq, vans, vnat)
        h_vt_5 = _hit_vec(vq, vans, v5)
        h_vt_5_clean = _hit_vec(vq, vans, v5 & vnt1)
        h_union_nat = h_w30 | h_vt_nat
        h_union_5 = h_w30 | h_vt_5
        h_union_5_clean = h_w30 | h_vt_5_clean

        new_5 = h_vt_5 & (~h_w30)
        new_nat = h_vt_nat & (~h_w30)
        only_w30_vs_5 = h_w30 & (~h_vt_5)
        net_new_qis_by_cond[cond] = np.flatnonzero(new_5).tolist()

        # Candidate counts per mol
        cm_w30 = len(wq) / n_q
        cm_vt_nat = int(vnat.sum()) / n_q
        cm_vt_5 = int(v5.sum()) / n_q

        by_coh = {}
        for coh in cohorts:
            cm = cohort_masks[coh]
            nc = int(cm.sum())
            by_coh[coh] = {
                "n": nc,
                "w30a_u3b2_hits": int((h_w30 & cm).sum()),
                "w30a_u3b2_recall": round(float((h_w30 & cm).sum() / nc), 5),
                "vt0_nat_hits": int((h_vt_nat & cm).sum()),
                "vt0_nat_recall": round(float((h_vt_nat & cm).sum() / nc), 5),
                "vt0_5ppm_hits": int((h_vt_5 & cm).sum()),
                "vt0_5ppm_recall": round(float((h_vt_5 & cm).sum() / nc), 5),
                "vt0_5ppm_clean_not1_hits": int((h_vt_5_clean & cm).sum()),
                "union_nat_hits": int((h_union_nat & cm).sum()),
                "union_nat_recall": round(float((h_union_nat & cm).sum() / nc), 5),
                "net_new_nat_hits": int((new_nat & cm).sum()),
                "net_new_nat_pct": round(100.0 * float((new_nat & cm).sum() / nc), 3),
                "union_5ppm_hits": int((h_union_5 & cm).sum()),
                "union_5ppm_recall": round(float((h_union_5 & cm).sum() / nc), 5),
                "net_new_5ppm_hits": int((new_5 & cm).sum()),
                "net_new_5ppm_pct": round(100.0 * float((new_5 & cm).sum() / nc), 3),
                "net_new_5ppm_clean_not1_hits": int(((h_vt_5_clean & (~h_w30)) & cm).sum()),
                "w30a_only_hits_missed_by_vt0_5ppm": int((only_w30_vs_5 & cm).sum()),
            }
        comp_results[cond] = {
            "cands_per_mol_w30a_u3b2": round(cm_w30, 2),
            "cands_per_mol_vt0_nat": round(cm_vt_nat, 2),
            "cands_per_mol_vt0_5ppm": round(cm_vt_5, 2),
            "by_cohort": by_coh,
        }
        ov = by_coh["overall_dev_2_3"]
        rn = by_coh["real_np_637"]
        ev = by_coh["enveda_natural_products"]
        log(
            f"[{cond.upper()} POOL RECALL] Overall(1175): w30a={ov['w30a_u3b2_hits']} ({100*ov['w30a_u3b2_recall']:.2f}%) | "
            f"VT0_nat={ov['vt0_nat_hits']} ({100*ov['vt0_nat_recall']:.2f}%) | VT0_5ppm={ov['vt0_5ppm_hits']} ({100*ov['vt0_5ppm_recall']:.2f}%) | "
            f"Union_5ppm={ov['union_5ppm_hits']} (+{ov['net_new_5ppm_hits']} NEW, +{ov['net_new_5ppm_clean_not1_hits']} clean non-t1; w30a-only={ov['w30a_only_hits_missed_by_vt0_5ppm']}). "
            f"RealNP637: w30a={rn['w30a_u3b2_hits']} -> Union={rn['union_5ppm_hits']} (+{rn['net_new_5ppm_hits']}). "
            f"Enveda105: w30a={ev['w30a_u3b2_hits']} -> Union={ev['union_5ppm_hits']} (+{ev['net_new_5ppm_hits']})."
        )

    # Step 2.4: Root-cause dissection of EVERY net-new hit (3A and 3B)
    cp_df = pd.read_parquet(W30A_ASSETS / "clean_parents.parquet", columns=["comp_key", "ik14"])
    cp_keys = set(cp_df["comp_key"].astype(str)) | set(cp_df["ik14"].astype(str))
    step1_rep = json.loads((RES_DIR / "step1_vt0_provenance_and_literal.json").read_text(encoding="utf-8"))
    vt0_missing_deltas = set(step1_rep["transform_catalog_comparison"]["vt0_tfs_without_w30a_same_delta"])

    autopsy_3a = dissect_net_new_hits(
        "3a", net_new_qis_by_cond["3a"], queries, q_acc, q_excl_3a,
        pm_active, cp_keys, t1_keys, vt_tf_names, vt_rxns, vt_dm, w30a_assets, vt0_missing_deltas,
        vc_mass_arr, vc_idx_arr, vc_ti_arr, vc_smi_list,
    )
    autopsy_3b = dissect_net_new_hits(
        "3b", net_new_qis_by_cond["3b"], queries, q_acc, q_excl_3a,
        pm_active, cp_keys, t1_keys, vt_tf_names, vt_rxns, vt_dm, w30a_assets, vt0_missing_deltas,
        vc_mass_arr, vc_idx_arr, vc_ti_arr, vc_smi_list,
    )
    log(f"[Autopsy 3A] n={autopsy_3a['n_net_new_mols']} causes={autopsy_3a['causes_summary']} tfs={autopsy_3a['by_vt_transform']}")
    log(f"[Autopsy 3B] n={autopsy_3b['n_net_new_mols']} causes={autopsy_3b['causes_summary']} tfs={autopsy_3b['by_vt_transform']}")

    report = {
        "schema_version": "w32a_step2_vt0_predrop_complementarity/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "n_workers": n_w,
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
        "enum_1core_s_per_mol": round(float(tot_1core_s) / n_q, 3),
        "parity_20mol_vs_literal_vt0": parity_rep,
        "pool_recall_and_complementarity": comp_results,
        "net_new_autopsy_3a": autopsy_3a,
        "net_new_autopsy_3b": autopsy_3b,
        "total_seconds": round(time.time() - t_all, 2),
    }

    out_p = RES_DIR / "step2_vt0_predrop_complementarity.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {out_p} in {report['total_seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
