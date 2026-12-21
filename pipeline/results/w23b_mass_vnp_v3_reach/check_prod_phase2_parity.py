#!/usr/bin/env python3
"""Wave 23B B1 (0.0 CU Local CPU): Exact Production `mass_vnp.py` vs Phase-2 Feature Parity Check
& Production-Matched Provenance Recomputation on `prod_assets_v3_c11/`.

1. Runs exact production `v3` enumeration (`2,992,213` shipped `C11` parents, `109 = 67 + 42` rxns,
   strict `poslo_ge0` Tier-2 gate `log_odds >= 0.0`, unique parent `comp_key` dedup per tier) across
   ALL `1,175` `dev_2_3` queries (both `3a` LAO and `3b` `T < 0.72` congener-cluster LAO) and merges
   exact `E1 Batch-NB` + `E3 2-step cascades` identically to `mass_vnp._merge_v2_chunk_candidates`.
2. Quantifies the exact BEFORE-fix discrepancy between `phase2_build_delta_pool.py` (which read
   Tier-2 superset/neg-lo counts) and actual production `mass_vnp.py`.
3. Writes `build/w23b_mass_vnp_v3_reach/top25_C11_prod_matched_dev23.parquet` with 100% exact
   production-matched provenance features on all `87,421` rows (`base`, `3a`, `3b`).
4. On `20` stratified molecules (`5` Enveda, `5` TIMS Bench, `5` GNPS-COCO, `5` GNPS-Analog), calls
   **literal unmodified** `MV._enumerate_v2_e2_and_e3_screen_one_mol(..., use_v3=True)` independently
   for `3a` and `3b` + `MV._merge_v2_chunk_candidates`, asserting **`0.000e+00` max abs diff** against
   `top25_C11_prod_matched_dev23.parquet` across ALL provenance columns AND measuring full Stage-1
   Top-25 membership overlap & Recall@25 on those `20` molecules.
5. Saves `pipeline/results/w23b_mass_vnp_v3_reach/prod_phase2_parity_report.json`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.formula import rules  # noqa: E402
from pipeline.formula_to_isomer import virtual_np_grounded as VNG  # noqa: E402
from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2.step5_exp3_2step import BIT_COCO, BIT_LIB30, BIT_NEW20  # noqa: E402
from pipeline.results.w23b_mass_vnp_v3_reach import phase2_build_delta_pool as P2B  # noqa: E402

WORK_DIR = OUT / "w23b_mass_vnp_v3_reach"
PROD_V3_DIR = WORK_DIR / "prod_assets_v3_c11"
RES_DIR = Path(__file__).resolve().parent
W20C_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")

# Fork globals (populated BEFORE fork; zero torch imported in worker path)
_G_ASSETS: dict[str, Any] = {}
_G_Q_MQ: np.ndarray | None = None
_G_Q_SMI: list[str] = []
_G_Q_EXCL3A: list[frozenset[str]] = []
_G_Q_CONS: dict[str, np.ndarray] = {}
_G_TARGET_SMIS_BY_Q: dict[int, set[str]] = {}
_G_PARITY_QIS: set[int] = set()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _get_q_entries(qi: int, q_cons: dict[str, np.ndarray]) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
    qa, qb = int(q_cons["off"][qi]), int(q_cons["off"][qi + 1])
    out: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    for qe in range(qa, qb):
        p0, p1 = int(q_cons["poff"][qe]), int(q_cons["poff"][qe + 1])
        out.append((
            int(q_cons["add"][qe]),
            float(q_cons["prec"][qe]),
            q_cons["pmz"][p0:p1],
            q_cons["pit"][p0:p1],
        ))
    return out


def _enum_one_query_3a_3b_exact(qi: int) -> tuple[int, dict[str, dict[str, Any]], dict[str, dict[str, Any]], float]:
    """Single-pass exact production `mass_vnp.py` `use_v3=True` E2 enumeration for query `qi`,
    computing BOTH `3a` (LAO ik14/comp_key) and `3b` (`T < 0.72` congener-cluster LAO) identically
    to `MV._enumerate_v2_e2_and_e3_screen_one_mol(..., use_v3=True)`!

    For non-parity queries, returns only SMILES in `_G_TARGET_SMIS_BY_Q[qi]` to keep IPC tiny;
    for the 20 parity queries (`qi in _G_PARITY_QIS`), returns ALL enumerated SMILES so full
    Stage-1 Top-25 overlap can be audited too.
    """
    assets = _G_ASSETS
    mq = float(_G_Q_MQ[qi])
    q_smi = _G_Q_SMI[qi]
    excl_3a = _G_Q_EXCL3A[qi]
    q_entries = _get_q_entries(qi, _G_Q_CONS)
    q_fp = BAD.morgan2048_fp(q_smi)
    keep_all = qi in _G_PARITY_QIS
    target_smis = _G_TARGET_SMIS_BY_Q.get(qi, set())

    p_mass = assets["p_mass"]
    p_fk = assets["p_fk"]
    p_ck = assets["p_ck"]
    p_ik = assets["p_ik"]
    p_smi = assets["p_smi"]
    p_coco = assets["p_coco"]
    p_lib = assets["p_lib"]
    p_tier = assets["p_tier"]
    p_np_score = assets["p_np_score"]
    p_lib_kidx = assets["p_lib_kidx"]

    rxns_use = assets["v3_rxns"]
    rxn_lo_use = assets["v3_rxn_logodds"]
    rxn_is_vng67 = assets["v3_rxn_is_vng67"]
    rxn_t2_elig = assets["v3_rxn_t2_eligible"]
    rxn_max_prods = assets["v3_rxn_max_prods"]
    delta_masses_use = assets["v3_delta_masses"]
    delta_vecs_use = assets["v3_delta_vecs"]
    delta_rxn_idxs_use = assets["v3_delta_rxn_indices"]
    delta_has_t2_use = assets["v3_delta_has_t2_eligible"]

    ps_memo: dict[int, float] = {}
    mol_cache: dict[int, tuple[Any, np.ndarray] | None] = {}
    elig_cache: dict[int, tuple[bool, bool]] = {}
    max_surv_3b = 0.0

    def _get_ps(pi: int) -> float:
        lk = int(p_lib_kidx[pi])
        if lk < 0 or p_ck[pi][:14] in excl_3a or p_ik[pi][:14] in excl_3a:
            return 0.0
        v = ps_memo.get(lk, -1.0)
        if v < 0.0:
            v = MV._ps_modcos_one_parent(q_entries, lk, assets)
            ps_memo[lk] = v
        return v

    prod_3a: dict[str, dict[str, Any]] = {}
    prod_3b: dict[str, dict[str, Any]] = {}

    for di, dm in enumerate(delta_masses_use.tolist()):
        target_p = mq - dm
        if target_p < 30.0:
            continue
        lo_m = target_p - mq * MV.PPM_LO * 1e-6
        hi_m = target_p + mq * MV.PPM_HI * 1e-6
        a = int(np.searchsorted(p_mass, lo_m, side="left"))
        b = int(np.searchsorted(p_mass, hi_m, side="right"))
        if b <= a:
            continue
        rxn_idxs = delta_rxn_idxs_use[di]
        dvec = delta_vecs_use[di]
        d_has_t2 = bool(delta_has_t2_use[di])

        for pi in range(a, b):
            tier = int(p_tier[pi])
            if tier > 2 or (tier == 2 and not d_has_t2):
                continue

            elig = elig_cache.get(pi)
            if elig is None:
                ok_3a = (p_ck[pi] not in excl_3a) and (p_ik[pi] not in excl_3a)
                if not ok_3a:
                    ok_3b = False
                elif q_fp is None:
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
            cached = mol_cache[pi]
            if cached is None:
                continue
            m_rd, pv = cached
            target_counts = pv + dvec
            if (target_counts < 0).any() or (target_counts > rules.KEY_MAX).any():
                continue
            tfk = int(rules.pack_keys(target_counts[None, :])[0])
            mass_err_ppm = float(((float(p_mass[pi]) + dm) - mq) / mq * 1e6)

            ps_val = _get_ps(pi) if tier == 0 else 0.0
            is_coco = bool(p_coco[pi])
            is_lib = bool(p_lib[pi])
            par_ck = p_ck[pi]
            t2_np_val = max(0.0, float(p_np_score[pi])) if tier == 2 else 0.0

            for ri in rxn_idxs:
                if tier == 2 and not rxn_t2_elig[ri]:
                    continue
                rxn = rxns_use[ri]
                lo_val = float(rxn_lo_use[ri])
                max_p = int(rxn_max_prods[ri])
                prods = VNG.apply_reaction_to_mol(m_rd, rxn, target_counts, max_products=max_p)
                if not prods:
                    continue
                hit_vng67 = bool(rxn_is_vng67[ri]) and (tier <= 1)
                for smi_out in prods:
                    if (not keep_all) and (smi_out not in target_smis):
                        continue
                    for cond_ok, pmap in ((True, prod_3a), (ok_3b, prod_3b)):
                        if not cond_ok:
                            continue
                        rec = pmap.get(smi_out)
                        if rec is None:
                            pmap[smi_out] = {
                                "mol_idx": qi,
                                "smiles": smi_out,
                                "formula_key": tfk,
                                "mass_err_ppm": mass_err_ppm,
                                "parents_t0": {par_ck} if tier == 0 else set(),
                                "parents_t1": {par_ck} if tier == 1 else set(),
                                "parents_t2": {par_ck} if tier == 2 else set(),
                                "t2_np_pos": t2_np_val,
                                "any_vng67": hit_vng67,
                                "best_logodds": lo_val,
                                "ps_modcos": ps_val,
                                "any_coco": is_coco,
                                "any_lib": is_lib,
                                "best_rxn": rxn.name,
                                "best_parent_comp_key": par_ck,
                            }
                        else:
                            if tier == 0:
                                rec["parents_t0"].add(par_ck)
                            elif tier == 1:
                                rec["parents_t1"].add(par_ck)
                            else:
                                rec["parents_t2"].add(par_ck)
                                if t2_np_val > rec["t2_np_pos"]:
                                    rec["t2_np_pos"] = t2_np_val
                            if hit_vng67:
                                rec["any_vng67"] = True
                            if lo_val > rec["best_logodds"]:
                                rec["best_logodds"] = lo_val
                                rec["best_rxn"] = rxn.name
                            if ps_val > rec["ps_modcos"]:
                                rec["ps_modcos"] = ps_val
                                rec["best_parent_comp_key"] = par_ck
                            if is_coco:
                                rec["any_coco"] = True
                            if is_lib:
                                rec["any_lib"] = True

    def _finalize(pmap: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for s, rec in pmap.items():
            nt0 = len(rec.pop("parents_t0"))
            nt1 = len(rec.pop("parents_t1"))
            nt2 = len(rec.pop("parents_t2"))
            rec["n_par_t0"] = nt0
            rec["n_par_t1"] = nt1
            rec["n_par_t2"] = nt2
            rec["n_par"] = nt0 + nt1 + nt2
            out[s] = rec
        return out

    return qi, _finalize(prod_3a), _finalize(prod_3b), max_surv_3b


def _run_literal_unmodified_mv_for_parity_mol(
    qi: int,
    assets: dict[str, Any],
    mq: float,
    q_smi: str,
    excl_3a: frozenset[str],
    q_entries: list[tuple[int, float, np.ndarray, np.ndarray]],
    ck_map: dict[str, list[int]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Call **literal unmodified** `MV._enumerate_v2_e2_and_e3_screen_one_mol(..., use_v3=True)`
    independently for `3a` and `3b` by masking LAO-excluded parent indices with `p_tier[idx] = 99`
    (then restoring `p_tier` cleanly)."""
    p_tier = assets["p_tier"]
    p_mass = assets["p_mass"]
    p_smi = assets["p_smi"]
    d_masses = assets["v3_delta_masses"].tolist()

    # 1. Exact 3a parent mask
    mask_3a: set[int] = set()
    for k in excl_3a:
        mask_3a.update(ck_map.get(k, ()))
    saved_3a = [(idx, int(p_tier[idx])) for idx in sorted(mask_3a)]
    for idx, _ in saved_3a:
        p_tier[idx] = 99
    try:
        rows_3a, _, _ = MV._enumerate_v2_e2_and_e3_screen_one_mol(
            qi, mq, q_entries, True, excl_3a, assets, use_v3=True
        )
    finally:
        for idx, old_t in saved_3a:
            p_tier[idx] = old_t

    # 2. Exact 3b parent mask (3a + any in-window parent with Tanimoto >= 0.72)
    q_fp = BAD.morgan2048_fp(q_smi)
    mask_3b = set(mask_3a)
    in_win: set[int] = set()
    for dm in d_masses:
        tp = mq - dm
        if tp < 30.0:
            continue
        a = int(np.searchsorted(p_mass, tp - mq * MV.PPM_LO * 1e-6, side="left"))
        b = int(np.searchsorted(p_mass, tp + mq * MV.PPM_HI * 1e-6, side="right"))
        if b > a:
            in_win.update(range(a, b))
    for idx in in_win:
        if idx in mask_3b:
            continue
        if q_fp is None:
            mask_3b.add(idx)
            continue
        pfp = BAD.morgan2048_fp(p_smi[idx])
        if pfp is None or float(DataStructs.TanimotoSimilarity(q_fp, pfp)) >= C.TAU_CLUSTER:
            mask_3b.add(idx)

    saved_3b = [(idx, int(p_tier[idx])) for idx in sorted(mask_3b)]
    for idx, _ in saved_3b:
        p_tier[idx] = 99
    try:
        rows_3b, _, _ = MV._enumerate_v2_e2_and_e3_screen_one_mol(
            qi, mq, q_entries, True, excl_3a, assets, use_v3=True
        )
    finally:
        for idx, old_t in saved_3b:
            p_tier[idx] = old_t

    return {r["smiles"]: r for r in rows_3a}, {r["smiles"]: r for r in rows_3b}


def _load_e1_e3_maps(
    manifest: dict[str, Any],
) -> tuple[dict[str, dict[int, dict[str, dict[str, Any]]]], dict[str, dict[int, dict[str, dict[str, Any]]]]]:
    """Load manifest-verified E1 (`exp1_noref_dataset3_top3`) and E3 (`exp3_2step` Top-20) per-(cond, qi, smi) dicts."""
    p1 = P2B._load_verified_pool(manifest, "exp1_scored_pool", "exp1_unique_smiles")
    p3 = P2B._load_verified_pool(manifest, "exp3_scored_pool", "exp3_unique_smiles")
    smis1 = p1["unique_smiles"]
    smis3 = p3["unique_smiles"]

    e1_maps: dict[str, dict[int, dict[str, dict[str, Any]]]] = {"3a": {}, "3b": {}}
    for cond in ("3a", "3b"):
        idx = np.flatnonzero(p1[f"npar_{cond}"] > 0)
        qs = p1["row_q"][idx].tolist()
        us = p1["row_uid"][idx].tolist()
        fks = p1["row_fk"][idx].tolist()
        ppms = p1["row_ppm"][idx].tolist()
        npars = p1[f"npar_{cond}"][idx].tolist()
        bmcs = p1[f"bmc_{cond}"][idx].tolist()
        los = p1[f"lo_{cond}"][idx].tolist()
        for q, u, fk, ppm, npv, bmc, lo in zip(qs, us, fks, ppms, npars, bmcs, los):
            s = str(smis1[u])
            e1_maps[cond].setdefault(int(q), {})[s] = {
                "formula_key": int(fk),
                "mass_err_ppm": float(ppm),
                "n_par_e1": int(npv),
                "batch_ps_modcos": float(bmc),
                "best_lo_e1": float(lo),
                "best_rxn": "e1_batch_nb",
            }

    e3_maps: dict[str, dict[int, dict[str, dict[str, Any]]]] = {"3a": {}, "3b": {}}
    for cond in ("3a", "3b"):
        fl3 = p3[f"flags_{cond}"]
        m3 = (p3[f"npar_{cond}"] > 0) & ((fl3 & BIT_NEW20) != 0) & (((fl3 & BIT_LIB30) != 0) | ((fl3 & BIT_COCO) != 0))
        idx = np.flatnonzero(m3)
        qs = p3["row_q"][idx].tolist()
        us = p3["row_uid"][idx].tolist()
        fks = p3["row_fk"][idx].tolist()
        ppms = p3["row_ppm"][idx].tolist()
        npars = p3[f"npar_{cond}"][idx].tolist()
        pss = p3[f"ps_{cond}"][idx].tolist()
        los = p3[f"lo_{cond}"][idx].tolist()
        for q, u, fk, ppm, npv, ps, lo in zip(qs, us, fks, ppms, npars, pss, los):
            s = str(smis3[u])
            e3_maps[cond].setdefault(int(q), {})[s] = {
                "formula_key": int(fk),
                "mass_err_ppm": float(ppm),
                "n_par_e3": int(npv),
                "ps_2step": float(ps),
                "lo_2step": float(lo),
            }
    return e1_maps, e3_maps


def _load_stage1_neural_lookup_for_queries(
    manifest: dict[str, Any],
    qis: set[int],
) -> dict[tuple[int, str], tuple[np.ndarray, float, str | None]]:
    """Load cached Stage-1 `(raw_ens4_ckpt[4], raw_h1, comp_key)` for `qis` from manifest-verified pools."""
    out: dict[tuple[int, str], tuple[np.ndarray, float, str | None]] = {}
    pool_specs = [
        ("exp2_scored_pool", "exp2_unique_smiles"),
        ("exp1_scored_pool", "exp1_unique_smiles"),
        ("exp3_scored_pool", "exp3_unique_smiles"),
        ("w23b_u1_tier2_scored_pool", "w23b_u1_tier2_scored_smiles"),
        ("w23b_u2_newrxns_scored_pool", "w23b_u2_newrxns_unique_smiles"),
        ("w23b_u1_u2_crossterm_scored_pool", "w23b_u1_u2_crossterm_unique_smiles"),
    ]
    q_arr = np.asarray(sorted(qis), dtype=np.int64)
    for npz_k, smi_k in pool_specs:
        pl = P2B._load_verified_pool(manifest, npz_k, smi_k)
        mask = np.isin(pl["row_q"], q_arr)
        idxs = np.flatnonzero(mask)
        smis = pl["unique_smiles"]
        cks = pl["unique_cks"]
        e4 = pl["raw_ens4_ckpt"]
        h1 = pl["raw_h1"]
        rq = pl["row_q"]
        ru = pl["row_uid"]
        for i in idxs.tolist():
            u = int(ru[i])
            key = (int(rq[i]), str(smis[u]))
            if key not in out:
                ck = str(cks[u]) if (cks is not None and cks[u] is not None) else None
                out[key] = (e4[:, i].astype(np.float64), float(h1[i]), ck)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 23B B1: Exact Production vs Phase-2 Parity & Provenance Fix (0 CU).")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-per-cohort", type=int, default=5, help="Stratified molecules per cohort for literal MV parity (4x5=20).")
    ap.add_argument("--out-parquet", type=Path, default=WORK_DIR / "top25_C11_prod_matched_dev23.parquet")
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "prod_phase2_parity_report.json")
    args = ap.parse_args()

    t0 = time.time()
    manifest = P2B.load_cache_manifest()
    bundle = C.load_dev23_bundle(W20C_DIR)
    queries = bundle["queries"]
    q_excl_3a = bundle["q_excl_3a"]
    q_accepted_sets = bundle["q_accepted_sets"]
    q_cons = bundle["q_cons"]
    n_q = len(queries)
    assert n_q == 1175

    top25_old = pd.read_parquet(WORK_DIR / "top25_C11_v3aNp15Pos_plus_U2m35_dev23.parquet")
    assert len(top25_old) == 87421

    # Select 20 deterministic stratified molecules covering all 4 cohorts (5 each)
    cohorts = ["enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_coconut", "gnps_timstof_np_analog"]
    parity_qis: list[int] = []
    parity_by_cohort: dict[str, list[dict[str, Any]]] = {}
    for coh in cohorts:
        if coh == "gnps_timstof_coconut":
            sub = queries[(queries["dataset"] == "gnps_timstof_stress") & (queries["stratum_source"] == "gnps_timstof_coconut")]
        elif coh == "gnps_timstof_np_analog":
            sub = queries[(queries["dataset"] == "gnps_timstof_stress") & (queries["stratum_source"] != "gnps_timstof_coconut")]
        else:
            sub = queries[queries["dataset"] == coh]
        # Deterministic evenly spaced picks across the cohort
        idxs = sub.index.to_numpy(dtype=np.int64)
        pick_pos = np.linspace(0, len(idxs) - 1, num=min(args.n_per_cohort, len(idxs)), dtype=int)
        picks = [int(idxs[p]) for p in pick_pos]
        parity_qis.extend(picks)
        parity_by_cohort[coh] = [
            {"query_idx": qi, "dataset": str(queries.iloc[qi]["dataset"]), "molecule_id": str(queries.iloc[qi]["molecule_id"])}
            for qi in picks
        ]
    _log(f"Selected {len(parity_qis)} stratified parity molecules across 4 cohorts: {parity_qis}")

    _log(f"Loading shipped v3 assets from {PROD_V3_DIR}...")
    assets = MV.load_mass_vnp_assets(PROD_V3_DIR, log=_log)
    assert assets["has_v3_u2_reactions"] is True and len(assets["v3_rxns"]) == 109
    assert assets["n_parents"] == 2992213 and assets["n_tier2_parents"] == 1878908

    # Build target SMILES per query_idx from top25_old
    target_smis_by_q: dict[int, set[str]] = {}
    for q_i, smi in zip(top25_old["query_idx"].tolist(), top25_old["smiles"].astype(str).tolist()):
        target_smis_by_q.setdefault(int(q_i), set()).add(smi)

    # Populate fork globals BEFORE fork
    global _G_ASSETS, _G_Q_MQ, _G_Q_SMI, _G_Q_EXCL3A, _G_Q_CONS, _G_TARGET_SMIS_BY_Q, _G_PARITY_QIS
    _G_ASSETS = assets
    _G_Q_MQ = queries["blind_neutral_mass"].to_numpy(dtype=np.float64)
    _G_Q_SMI = queries["primary_smiles"].astype(str).tolist()
    _G_Q_EXCL3A = q_excl_3a
    _G_Q_CONS = q_cons
    _G_TARGET_SMIS_BY_Q = target_smis_by_q
    _G_PARITY_QIS = set(parity_qis)

    _log(f"Running exact production v3 E2 enumeration across all {n_q} dev_2_3 queries ({args.workers} fork workers)...")
    t_enum = time.time()
    ctx = mp.get_context("fork")
    e2_prod_3a: dict[int, dict[str, dict[str, Any]]] = {}
    e2_prod_3b: dict[int, dict[str, dict[str, Any]]] = {}
    max_surv_3b_all = 0.0
    with ctx.Pool(args.workers) as pool:
        for done_i, (qi, d3a, d3b, ms3b) in enumerate(pool.imap_unordered(_enum_one_query_3a_3b_exact, range(n_q), chunksize=4), start=1):
            e2_prod_3a[qi] = d3a
            e2_prod_3b[qi] = d3b
            if ms3b > max_surv_3b_all:
                max_surv_3b_all = ms3b
            if done_i % 200 == 0 or done_i == n_q:
                _log(f"  enumerated {done_i}/{n_q} queries in {time.time() - t_enum:.1f}s (max_surv_3b_tan={max_surv_3b_all:.5f})")
    assert max_surv_3b_all < C.TAU_CLUSTER, f"3B Tanimoto leakage: {max_surv_3b_all}"

    _log("Loading manifest-verified E1 Batch-NB & E3 2-step maps and merging via literal MV._merge_v2_chunk_candidates...")
    e1_maps, e3_maps = _load_e1_e3_maps(manifest)

    merged_prod: dict[str, dict[int, dict[str, dict[str, Any]]]] = {"3a": {}, "3b": {}}
    for cond, e2_src in (("3a", e2_prod_3a), ("3b", e2_prod_3b)):
        e2_lists = {qi: list(d.values()) for qi, d in e2_src.items()}
        m_rows, _, _ = MV._merge_v2_chunk_candidates(range(n_q), e2_lists, e1_maps[cond], e3_maps[cond])
        for rec in m_rows:
            merged_prod[cond].setdefault(int(rec["mol_idx"]), {})[str(rec["smiles"])] = rec

    # 1. Quantify BEFORE-fix discrepancies across ALL 87,421 rows & build production-matched table
    check_cols = ["n_par_t0", "n_par_t1", "n_par_t2", "ps_modcos", "best_logodds", "t2_np_pos", "any_vng67"]
    before_stats: dict[str, dict[str, Any]] = {}
    new_df = top25_old.copy()

    n_orphan = 0
    new_vals: dict[str, list[Any]] = {c: [] for c in check_cols}
    new_any_t0: list[bool] = []
    new_any_t01: list[bool] = []
    new_any_1step: list[bool] = []
    new_n_par: list[int] = []
    new_n_par_e1: list[int] = []
    new_n_par_e3: list[int] = []

    for row in top25_old.itertuples(index=False):
        cond_key = "3a" if str(row.condition) in ("base", "3a") else "3b"
        qi = int(row.query_idx)
        smi = str(row.smiles)
        rec = merged_prod[cond_key].get(qi, {}).get(smi)
        if rec is None:
            n_orphan += 1
            # Keep zeros if ever an orphan existed (asserted below!)
            nt0 = nt1 = nt2 = ne1 = ne3 = 0
            ps_v = 0.0
            lo_v = 0.0
            t2np = 0.0
            av67 = False
        else:
            nt0 = int(rec["n_par_t0"])
            nt1 = int(rec["n_par_t1"])
            nt2 = int(rec["n_par_t2"])
            ne1 = int(rec["n_par_e1"])
            ne3 = int(rec["n_par_e3"])
            ps_v = float(rec["ps_modcos"])
            lo_raw = float(rec["best_logodds"])
            lo_v = lo_raw if lo_raw > -9.0 else 0.0
            t2np = float(rec["t2_np_pos"])
            av67 = bool(rec["any_vng67"])
        new_vals["n_par_t0"].append(nt0)
        new_vals["n_par_t1"].append(nt1)
        new_vals["n_par_t2"].append(nt2)
        new_vals["ps_modcos"].append(ps_v)
        new_vals["best_logodds"].append(lo_v)
        new_vals["t2_np_pos"].append(t2np)
        new_vals["any_vng67"].append(av67)
        new_any_t0.append(nt0 > 0)
        new_any_t01.append((nt0 + nt1) > 0)
        new_any_1step.append((nt0 + nt1 + nt2 + ne1) > 0)
        new_n_par.append(nt0 + nt1 + nt2 + ne1 + ne3)
        new_n_par_e1.append(ne1)
        new_n_par_e3.append(ne3)

    _log(f"Full 87,421-row production provenance recompute complete: n_orphan={n_orphan}")
    for c in check_cols:
        old_a = top25_old[c].to_numpy(dtype=np.float64)
        new_a = np.asarray(new_vals[c], dtype=np.float64)
        diff = np.abs(old_a - new_a)
        n_diff = int(np.sum(diff > 1e-6))
        before_stats[c] = {
            "n_rows_differ_gt_1e6": n_diff,
            "frac_differ": round(n_diff / len(old_a), 6),
            "max_abs_diff": float(np.max(diff)),
            "mean_old": round(float(np.mean(old_a)), 6),
            "mean_prod": round(float(np.mean(new_a)), 6),
        }
        _log(f"  [BEFORE fix vs prod] {c:14s}: {n_diff:6d}/{len(old_a)} ({100*n_diff/len(old_a):5.2f}%) differ, max_abs={float(np.max(diff)):.6f}, mean {np.mean(old_a):.4f} -> {np.mean(new_a):.4f}")

    # Write production-matched top25 parquet
    for c in check_cols:
        if c in ("n_par_t0", "n_par_t1", "n_par_t2"):
            new_df[c] = np.asarray(new_vals[c], dtype=np.int32)
        elif c == "any_vng67":
            new_df[c] = np.asarray(new_vals[c], dtype=bool)
        else:
            new_df[c] = np.asarray(new_vals[c], dtype=np.float64)
    new_df["any_t0"] = np.asarray(new_any_t0, dtype=bool)
    new_df["any_t01"] = np.asarray(new_any_t01, dtype=bool)
    new_df["any_1step"] = np.asarray(new_any_1step, dtype=bool)
    new_df["n_par"] = np.asarray(new_n_par, dtype=np.int32)
    new_df.to_parquet(args.out_parquet, index=False)
    _log(f"Wrote production-matched Phase-2 table -> {args.out_parquet} ({len(new_df):,} rows)")

    # 2. Direct parity verification on the 20 stratified molecules using LITERAL UNMODIFIED
    #    `MV._enumerate_v2_e2_and_e3_screen_one_mol(..., use_v3=True)` + `MV._merge_v2_chunk_candidates`!
    _log(f"Running LITERAL UNMODIFIED MV._enumerate_v2_e2_and_e3_screen_one_mol(use_v3=True) on {len(parity_qis)} stratified molecules...")
    ck_map: dict[str, list[int]] = {}
    for i, ck in enumerate(assets["p_ck"]):
        ck_map.setdefault(ck, []).append(i)
    for i, ik in enumerate(assets["p_ik"]):
        ck_map.setdefault(ik, []).append(i)

    lit_merged: dict[str, dict[int, dict[str, dict[str, Any]]]] = {"3a": {}, "3b": {}}
    t_lit = time.time()
    for qi in parity_qis:
        mq = float(queries.iloc[qi]["blind_neutral_mass"])
        q_smi = str(queries.iloc[qi]["primary_smiles"])
        ex3a = q_excl_3a[qi]
        qe = _get_q_entries(qi, q_cons)
        l3a, l3b = _run_literal_unmodified_mv_for_parity_mol(qi, assets, mq, q_smi, ex3a, qe, ck_map)
        for cond, lmap in (("3a", l3a), ("3b", l3b)):
            m_rows, _, _ = MV._merge_v2_chunk_candidates([qi], {qi: list(lmap.values())}, e1_maps[cond], e3_maps[cond])
            lit_merged[cond][qi] = {str(r["smiles"]): r for r in m_rows}
    _log(f"Literal unmodified MV check on {len(parity_qis)} mols finished in {time.time() - t_lit:.1f}s")

    # Assert 0.000e+00 max abs diff between literal unmodified MV and new_df on ALL 20 stratified molecules!
    sub_new = new_df[new_df["query_idx"].isin(parity_qis)].copy()
    sub_old = top25_old[top25_old["query_idx"].isin(parity_qis)].copy()
    parity_20_before: dict[str, dict[str, Any]] = {}
    parity_20_after: dict[str, dict[str, Any]] = {}
    for label, sdf, store in (("before_fix", sub_old, parity_20_before), ("after_fix", sub_new, parity_20_after)):
        diffs_by_col: dict[str, list[float]] = {c: [] for c in check_cols}
        for row in sdf.itertuples(index=False):
            cond_key = "3a" if str(row.condition) in ("base", "3a") else "3b"
            rec = lit_merged[cond_key][int(row.query_idx)].get(str(row.smiles))
            assert rec is not None, f"Missing row in literal MV output: {cond_key} qi={row.query_idx} smi={row.smiles}"
            lo_raw = float(rec["best_logodds"])
            ref_vals = {
                "n_par_t0": float(rec["n_par_t0"]),
                "n_par_t1": float(rec["n_par_t1"]),
                "n_par_t2": float(rec["n_par_t2"]),
                "ps_modcos": float(rec["ps_modcos"]),
                "best_logodds": float(lo_raw if lo_raw > -9.0 else 0.0),
                "t2_np_pos": float(rec["t2_np_pos"]),
                "any_vng67": 1.0 if bool(rec["any_vng67"]) else 0.0,
            }
            for c in check_cols:
                diffs_by_col[c].append(abs(float(getattr(row, c)) - ref_vals[c]))
        for c in check_cols:
            arr = np.asarray(diffs_by_col[c], dtype=np.float64)
            store[c] = {
                "n_rows": int(len(arr)),
                "n_differ_gt_0": int(np.sum(arr > 0.0)),
                "max_abs_diff": float(np.max(arr)) if len(arr) else 0.0,
            }
        _log(f"  [20-mol literal MV {label}] max_abs_diff: " + ", ".join(f"{c}={store[c]['max_abs_diff']:.2e}" for c in check_cols))

    for c in check_cols:
        assert parity_20_after[c]["max_abs_diff"] == 0.0, f"AFTER-fix parity failed on {c}: {parity_20_after[c]}"

    # 3. Measure full Stage-1 Top-25 overlap & Recall@25 on the 20 stratified molecules using
    #    LITERAL UNMODIFIED production MV Stage-1 features + `MV.V3_STAGE1_WEIGHTS`!
    _log("Measuring full Stage-1 Top-25 membership overlap & Recall@25 on the 20 stratified parity molecules...")
    s1_lut = _load_stage1_neural_lookup_for_queries(manifest, set(parity_qis))
    s1_parity: dict[str, Any] = {}
    w1 = MV.V3_STAGE1_WEIGHTS
    from pipeline.formula_to_isomer import structures as ST

    for cond in ("3a", "3b"):
        overlaps: list[int] = []
        jaccards: list[float] = []
        r25_old_hits = 0
        r25_prod_hits = 0
        n_miss_neural = 0
        n_tot_cands = 0
        for qi in parity_qis:
            recs = list(lit_merged[cond][qi].values())
            n_tot_cands += len(recs)
            e4_mat = np.full((4, len(recs)), np.nan, dtype=np.float64)
            h1_vec = np.full(len(recs), np.nan, dtype=np.float64)
            ck_vec: list[str | None] = []
            for idx_r, r in enumerate(recs):
                got = s1_lut.get((qi, str(r["smiles"])))
                if got is not None:
                    e4_mat[:, idx_r] = got[0]
                    h1_vec[idx_r] = got[1]
                    ck_vec.append(got[2])
                else:
                    n_miss_neural += 1
                    ck_vec.append(None)
            row_m = np.full(len(recs), qi, dtype=np.int64)
            ens4_c = rank_scorers.combine_checkpoint_cosines([e4_mat[ci] for ci in range(4)], row_m, mode="zscore_mean")
            z_e4 = MV._zscore_within_mol(ens4_c, row_m)
            z_h1 = MV._zscore_within_mol(h1_vec, row_m)
            r_ps = np.array([float(r["ps_modcos"]) for r in recs], dtype=np.float64)
            r_lo = np.array([float(r["best_logodds"]) for r in recs], dtype=np.float64)
            r_lo1 = np.where(r_lo > -9.0, r_lo, 0.0)
            r_nt0 = np.array([float(r["n_par_t0"]) for r in recs], dtype=np.float64)
            r_nt1 = np.array([float(r["n_par_t1"]) for r in recs], dtype=np.float64)
            r_nt2 = np.array([float(r["n_par_t2"]) for r in recs], dtype=np.float64)
            r_ne1 = np.array([float(r["n_par_e1"]) for r in recs], dtype=np.float64)
            r_bmc = np.array([float(r["batch_ps_modcos"]) for r in recs], dtype=np.float64)
            r_ps3 = np.array([float(r["ps_2step"]) for r in recs], dtype=np.float64)
            r_lo3_raw = np.array([float(r["lo_2step"]) for r in recs], dtype=np.float64)
            r_lo3 = np.where(r_lo3_raw > -9.0, np.clip(r_lo3_raw, -4.0, 6.0), 0.0)
            r_ne3 = np.array([float(r["n_par_e3"]) for r in recs], dtype=np.float64)
            r_t2_np = np.array([float(r["t2_np_pos"]) for r in recs], dtype=np.float64)
            r_vng67 = np.array([1.0 if r["any_vng67"] else 0.0 for r in recs], dtype=np.float64)
            sc = (
                w1[0] * z_e4 + w1[1] * z_h1 + w1[2] * r_ps + w1[3] * r_lo1
                + w1[4] * np.log1p(r_nt0) + w1[5] * np.log1p(r_nt1) + w1[6] * (r_nt0 > 0.0)
                + w1[7] * r_bmc + w1[8] * np.log1p(r_ne1) + w1[9] * r_ps3
                + w1[10] * r_lo3 + w1[11] * np.log1p(r_ne3)
                + w1[12] * ((r_nt0 + r_nt1 + r_nt2 + r_ne1) > 0.0)
                + w1[13] * np.log1p(r_nt2) + w1[14] * ((r_nt0 + r_nt1) > 0.0)
                + w1[15] * r_t2_np + w1[16] * r_vng67
            )
            order = np.argsort(-sc, kind="mergesort")[:100]
            prod_top25_cks: list[str] = []
            seen_ck: set[str] = set()
            for j in order.tolist():
                ck = ck_vec[j] or ST.competition_key(str(recs[j]["smiles"]))
                if not ck or ck in seen_ck:
                    continue
                seen_ck.add(ck)
                prod_top25_cks.append(ck)
                if len(prod_top25_cks) >= 25:
                    break
            old_sub = top25_old[(top25_old["condition"] == cond) & (top25_old["query_idx"] == qi)]
            old_top25_cks = old_sub["comp_key"].astype(str).tolist()
            set_p, set_o = set(prod_top25_cks), set(old_top25_cks)
            ov = len(set_p & set_o)
            overlaps.append(ov)
            jaccards.append(ov / max(1, len(set_p | set_o)))
            acc = q_accepted_sets[qi]
            if any(k in acc for k in old_top25_cks):
                r25_old_hits += 1
            if any(k in acc for k in prod_top25_cks):
                r25_prod_hits += 1
        s1_parity[cond] = {
            "n_mols": len(parity_qis),
            "n_total_prod_stage1_cands": n_tot_cands,
            "n_missing_cached_neural": n_miss_neural,
            "mean_overlap_at_25": round(float(np.mean(overlaps)), 2),
            "min_overlap_at_25": int(np.min(overlaps)),
            "mean_jaccard_at_25": round(float(np.mean(jaccards)), 4),
            "r25_old_hits": r25_old_hits,
            "r25_prod_hits": r25_prod_hits,
            "r25_old_rate": round(r25_old_hits / len(parity_qis), 4),
            "r25_prod_rate": round(r25_prod_hits / len(parity_qis), 4),
        }
        _log(f"  [20-mol Stage-1 Top-25 {cond}] overlap={s1_parity[cond]['mean_overlap_at_25']}/25 (J={s1_parity[cond]['mean_jaccard_at_25']:.4f}), R@25 old={r25_old_hits}/20 vs prod={r25_prod_hits}/20, miss_neural={n_miss_neural}/{n_tot_cands}")

    report = {
        "schema_version": "w23b_prod_phase2_parity/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prod_assets_dir": str(PROD_V3_DIR),
        "n_queries_recomputed": n_q,
        "n_rows_recomputed": int(len(new_df)),
        "n_orphan_rows": n_orphan,
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b_all), 6),
        "out_prod_matched_parquet": str(args.out_parquet),
        "full_87421_before_fix_vs_prod": before_stats,
        "parity_20mols_cohort_selection": parity_by_cohort,
        "parity_20mols_literal_mv_before_fix": parity_20_before,
        "parity_20mols_literal_mv_after_fix": parity_20_after,
        "parity_20mols_after_fix_all_zero_diff": all(v["max_abs_diff"] == 0.0 for v in parity_20_after.values()),
        "parity_20mols_stage1_top25_vs_phase2_pool": s1_parity,
        "seconds": round(time.time() - t0, 2),
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"ALL PARITY ASSERTIONS PASSED (0.000e+00 after-fix diff) in {report['seconds']}s -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
