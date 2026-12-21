#!/usr/bin/env python3
"""U1 x U2 Cross-Term (Wave 23B): Exact Enumeration & `ens4 + W13-C1 H1` Scoring of
Selected Unsupervised U2 New NP Reactions on Tier-2 Parents (`0.0 CU`).

Enumerates:
  - `U2_poslo_hits1` (26 unsupervised `lo >= 0.0 & coco_hits >= 1` reactions) on ALL `2.93M` Tier-2 superset parents
  - `U2_hits1_lo_ge_m35` (42 unsupervised `lo >= -3.5 & coco_hits >= 1` reactions) on `P_v3_lean` (`275k` high-signal Tier-2 parents)

Strictly zero leakage (0 CASMI, 0 `sealed_1_3`, 0 `final_slice_t1`, 0 `e180`, exact 3A self-mask & 3B `T < 0.72`).
Saves `build/w23b_mass_vnp_v3_reach/u1_u2_crossterm_scored_pool.npz` + `u1_u2_crossterm_unique_smiles.parquet`.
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

from pipeline import fast_chem
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.paths import OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w23b_mass_vnp_v3_reach.u1_build_tier2_parents import BIT_BIO_META, BIT_PMID1_NP0
from pipeline.results.w23b_mass_vnp_v3_reach.u2_reactions_catalog import NEW_NP_REACTIONS

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
M_LEAN = BIT_BIO_META | BIT_PMID1_NP0

_SH: dict[str, Any] = {}


def _enum_cross_worker(qi: int) -> dict[str, Any]:
    from rdkit import DataStructs, RDLogger

    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    sh = _SH
    mq = float(sh["q_blind_mass"][qi])
    dm_lo = mq * 5.0 * 1e-6
    dm_hi = mq * 5.0 * 1e-6
    excl_3a: frozenset[str] = sh["q_excl_3a"][qi]
    q_fp = BAD.morgan2048_fp(sh["q_true_smiles"][qi])
    assert q_fp is not None

    p_mass: np.ndarray = sh["p_mass"]
    p_fk: np.ndarray = sh["p_fk"]
    p_ck: list[str] = sh["p_ck"]
    p_ik: list[str] = sh["p_ik"]
    p_smi: list[str] = sh["p_smi"]
    p_fl: np.ndarray = sh["p_fl"]
    p_np: np.ndarray = sh["p_np"]

    rxns = sh["rxns"]
    d_vecs = sh["d_vecs"]
    d_masses = sh["d_masses"]
    d_ridxs = sh["d_ridxs"]
    rxn_lo: np.ndarray = sh["rxn_lo"]
    rxn_is_poslo: np.ndarray = sh["rxn_is_poslo"]

    p_elig_cache: dict[int, tuple[bool, bool]] = {}
    p_mol_cache: dict[int, Any] = {}
    p_counts_cache: dict[int, np.ndarray] = {}

    # Aggregated per product SMILES:
    # [0:fk, 1:ppm, 2:fl_poslo_3a, 3:fl_poslo_3b, 4:fl_m35_lean_3a, 5:fl_m35_lean_3b,
    #  6:lo_3a, 7:lo_3b, 8:np_3a, 9:np_3b, 10:npar_pos_3a(set), 11:npar_pos_3b(set),
    #  12:npar_m35_3a(set), 13:npar_m35_3b(set)]
    agg: dict[str, list[Any]] = {}
    max_surv_3b = 0.0

    for di in range(len(d_masses)):
        dm = float(d_masses[di])
        lo = mq - dm - dm_lo
        hi = mq - dm + dm_hi
        if hi <= 0.0:
            continue
        i0 = int(np.searchsorted(p_mass, lo, side="left"))
        i1 = int(np.searchsorted(p_mass, hi, side="right"))
        if i1 <= i0:
            continue
        d_vec = d_vecs[di]
        r_idxs = d_ridxs[di]
        has_any_poslo = any(bool(rxn_is_poslo[ri]) for ri in r_idxs)

        for pidx in range(i0, i1):
            fl = int(p_fl[pidx])
            is_lean = (fl & M_LEAN) != 0
            if (not has_any_poslo) and (not is_lean):
                continue

            pc = p_counts_cache.get(pidx)
            if pc is None:
                pc = rules.unpack_keys([int(p_fk[pidx])])[0]
                p_counts_cache[pidx] = pc
            tc = pc + d_vec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any() or not rules.valid(tc.reshape(1, -1))[0]:
                continue

            if pidx not in p_mol_cache:
                p_mol_cache[pidx] = VNG._prepare_parent_mol(p_smi[pidx])
            pmol = p_mol_cache[pidx]
            if pmol is None:
                continue

            elig = p_elig_cache.get(pidx)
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
                p_elig_cache[pidx] = elig
            ok_3a, ok_3b = elig
            if not ok_3a:
                continue

            tc_key = int(rules.pack_keys(tc.reshape(1, -1))[0])
            prod_ppm = (float(p_mass[pidx]) + dm - mq) / mq * 1e6
            np_v = float(p_np[pidx])

            for ri in r_idxs:
                is_pos = bool(rxn_is_poslo[ri])
                if (not is_pos) and (not is_lean):
                    continue
                prods = VNG.apply_reaction_to_mol(pmol, rxns[ri], tc, max_products=rxns[ri].max_products_per_parent)
                if not prods:
                    continue
                lo_val = float(rxn_lo[ri])
                for psmi in prods:
                    rec = agg.get(psmi)
                    if rec is None:
                        rec = [tc_key, prod_ppm, 0, 0, 0, 0, -1e9, -1e9, -10.0, -10.0, set(), set(), set(), set()]
                        agg[psmi] = rec
                    if is_pos:
                        rec[2] |= fl
                        rec[10].add(pidx)
                    if is_lean:
                        rec[4] |= fl
                        rec[12].add(pidx)
                    if lo_val > rec[6]:
                        rec[6] = lo_val
                    if np_v > rec[8]:
                        rec[8] = np_v
                    if ok_3b:
                        if is_pos:
                            rec[3] |= fl
                            rec[11].add(pidx)
                        if is_lean:
                            rec[5] |= fl
                            rec[13].add(pidx)
                        if lo_val > rec[7]:
                            rec[7] = lo_val
                        if np_v > rec[9]:
                            rec[9] = np_v

    n_c = len(agg)
    smis_out = list(agg.keys())
    fk_out = np.empty(n_c, dtype=np.uint64)
    ppm_out = np.empty(n_c, dtype=np.float32)
    fl_pos_3a = np.empty(n_c, dtype=np.uint8)
    fl_pos_3b = np.empty(n_c, dtype=np.uint8)
    fl_m35_3a = np.empty(n_c, dtype=np.uint8)
    fl_m35_3b = np.empty(n_c, dtype=np.uint8)
    lo_3a = np.empty(n_c, dtype=np.float32)
    lo_3b = np.empty(n_c, dtype=np.float32)
    np_3a = np.empty(n_c, dtype=np.float32)
    np_3b = np.empty(n_c, dtype=np.float32)
    npar_pos_3a = np.empty(n_c, dtype=np.int16)
    npar_pos_3b = np.empty(n_c, dtype=np.int16)
    npar_m35_3a = np.empty(n_c, dtype=np.int16)
    npar_m35_3b = np.empty(n_c, dtype=np.int16)

    for j, s in enumerate(smis_out):
        r = agg[s]
        fk_out[j] = r[0]
        ppm_out[j] = r[1]
        fl_pos_3a[j] = r[2]
        fl_pos_3b[j] = r[3]
        fl_m35_3a[j] = r[4]
        fl_m35_3b[j] = r[5]
        lo_3a[j] = r[6] if r[6] > -1e8 else -10.0
        lo_3b[j] = r[7] if r[7] > -1e8 else -10.0
        np_3a[j] = r[8]
        np_3b[j] = r[9]
        npar_pos_3a[j] = min(32767, len(r[10]))
        npar_pos_3b[j] = min(32767, len(r[11]))
        npar_m35_3a[j] = min(32767, len(r[12]))
        npar_m35_3b[j] = min(32767, len(r[13]))

    return {
        "qi": qi,
        "seconds": time.perf_counter() - t0,
        "max_surv_3b": max_surv_3b,
        "smiles": smis_out,
        "fk": fk_out,
        "ppm": ppm_out,
        "fl_pos_3a": fl_pos_3a,
        "fl_pos_3b": fl_pos_3b,
        "fl_m35_3a": fl_m35_3a,
        "fl_m35_3b": fl_m35_3b,
        "lo_3a": lo_3a,
        "lo_3b": lo_3b,
        "np_3a": np_3a,
        "np_3b": np_3b,
        "npar_pos_3a": npar_pos_3a,
        "npar_pos_3b": npar_pos_3b,
        "npar_m35_3a": npar_m35_3a,
        "npar_m35_3b": npar_m35_3b,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--torch-threads", type=int, default=14)
    args = ap.parse_args()

    t0 = time.time()
    C.warmup_numba()
    bundle = C.load_dev23_bundle(W20C_CACHE_DIR)
    queries = bundle["queries"]
    n_q = bundle["n_q"]
    q_acc = bundle["q_accepted_sets"]
    q_true_fks = bundle["q_true_fks"]

    u2_lo = json.loads((OUT_DIR / "u2_rxn_logodds.json").read_text(encoding="utf-8"))
    rxn_meta = u2_lo["new_reactions"]
    # Select all 42 reactions in U2_hits1_lo_ge_m35 (strictly unsupervised: coco_hits>=1 & lo>=-3.5)
    rxns = [r for r in NEW_NP_REACTIONS if int(rxn_meta[r.name]["n_coco_hits"]) >= 1 and float(rxn_meta[r.name]["logodds"]) >= -3.5]
    rxn_lo = np.array([float(rxn_meta[r.name]["logodds"]) for r in rxns], dtype=np.float64)
    rxn_is_poslo = np.array([float(rxn_meta[r.name]["logodds"]) >= 0.0 for r in rxns], dtype=bool)
    by_delta: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for i, r in enumerate(rxns):
        by_delta[r.delta].append(i)
    u_deltas = list(by_delta.keys())
    d_vecs = [np.asarray(d, dtype=np.int64) for d in u_deltas]
    d_masses = np.array([float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in u_deltas], dtype=np.float64)
    d_ridxs = [by_delta[d] for d in u_deltas]

    t2 = pq.read_table(OUT_DIR / "tier2_parents_superset.parquet").to_pandas()
    C.log(
        f"Enumerating U1xU2 cross-term: {int(rxn_is_poslo.sum())} poslo rxns on {len(t2):,} Tier-2 parents "
        f"+ {len(rxns)} lo>=-3.5 rxns on P_v3_lean..."
    )

    global _SH
    _SH = {
        "q_blind_mass": queries["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_excl_3a": bundle["q_excl_3a"],
        "q_true_smiles": queries["primary_smiles"].astype(str).tolist(),
        "p_mass": t2["exact_mass"].to_numpy(dtype=np.float64),
        "p_fk": t2["formula_key"].to_numpy(dtype=np.uint64),
        "p_ck": t2["comp_key"].astype(str).tolist(),
        "p_ik": t2["ik14"].astype(str).tolist(),
        "p_smi": t2["smiles"].astype(str).tolist(),
        "p_fl": t2["t2_flags"].to_numpy(dtype=np.uint8),
        "p_np": t2["np_score"].to_numpy(dtype=np.float32),
        "rxns": rxns,
        "d_vecs": d_vecs,
        "d_masses": d_masses,
        "d_ridxs": d_ridxs,
        "rxn_lo": rxn_lo,
        "rxn_is_poslo": rxn_is_poslo,
    }

    n_w = min(int(args.workers), 16)
    parts: list[dict[str, Any]] = [None] * n_q  # type: ignore[list-item]
    with ProcessPoolExecutor(max_workers=n_w, mp_context=get_context("fork")) as ex:
        for res in ex.map(_enum_cross_worker, range(n_q), chunksize=8):
            parts[res["qi"]] = res
    max_surv_3b = max(p["max_surv_3b"] for p in parts)
    assert max_surv_3b < C.TAU_CLUSTER

    smi_to_uid: dict[str, int] = {}
    unique_smiles: list[str] = []
    tot_rows = sum(len(p["smiles"]) for p in parts)
    row_q = np.empty(tot_rows, dtype=np.int32)
    row_uid = np.empty(tot_rows, dtype=np.int32)
    row_fk = np.empty(tot_rows, dtype=np.uint64)
    row_ppm = np.empty(tot_rows, dtype=np.float32)
    fl_pos_3a = np.empty(tot_rows, dtype=np.uint8)
    fl_pos_3b = np.empty(tot_rows, dtype=np.uint8)
    fl_m35_3a = np.empty(tot_rows, dtype=np.uint8)
    fl_m35_3b = np.empty(tot_rows, dtype=np.uint8)
    lo_3a = np.empty(tot_rows, dtype=np.float32)
    lo_3b = np.empty(tot_rows, dtype=np.float32)
    np_3a = np.empty(tot_rows, dtype=np.float32)
    np_3b = np.empty(tot_rows, dtype=np.float32)
    npar_pos_3a = np.empty(tot_rows, dtype=np.int16)
    npar_pos_3b = np.empty(tot_rows, dtype=np.int16)
    npar_m35_3a = np.empty(tot_rows, dtype=np.int16)
    npar_m35_3b = np.empty(tot_rows, dtype=np.int16)
    q_offsets = np.zeros(n_q + 1, dtype=np.int64)

    cur = 0
    for qi, p in enumerate(parts):
        n_c = len(p["smiles"])
        q_offsets[qi] = cur
        if n_c:
            sl = slice(cur, cur + n_c)
            row_q[sl] = qi
            for j, s in enumerate(p["smiles"]):
                u = smi_to_uid.get(s)
                if u is None:
                    u = len(unique_smiles)
                    smi_to_uid[s] = u
                    unique_smiles.append(s)
                row_uid[cur + j] = u
            row_fk[sl] = p["fk"]
            row_ppm[sl] = p["ppm"]
            fl_pos_3a[sl] = p["fl_pos_3a"]
            fl_pos_3b[sl] = p["fl_pos_3b"]
            fl_m35_3a[sl] = p["fl_m35_3a"]
            fl_m35_3b[sl] = p["fl_m35_3b"]
            lo_3a[sl] = p["lo_3a"]
            lo_3b[sl] = p["lo_3b"]
            np_3a[sl] = p["np_3a"]
            np_3b[sl] = p["np_3b"]
            npar_pos_3a[sl] = p["npar_pos_3a"]
            npar_pos_3b[sl] = p["npar_pos_3b"]
            npar_m35_3a[sl] = p["npar_m35_3a"]
            npar_m35_3b[sl] = p["npar_m35_3b"]
            cur += n_c
    q_offsets[n_q] = cur
    C.log(f"U1xU2 cross-term enum done: {tot_rows:,} pairs ({tot_rows/n_q:.1f}/mol), {len(unique_smiles):,} unique SMILES")

    # Formula-filtered exact comp_keys for is_ans_all
    cand_ans_rows = []
    for qi in range(n_q):
        a0, a1 = int(q_offsets[qi]), int(q_offsets[qi + 1])
        tfks = q_true_fks[qi]
        if not tfks or a1 <= a0:
            continue
        fks_q = row_fk[a0:a1]
        for tfk in tfks:
            for h in np.flatnonzero(fks_q == np.uint64(tfk)).tolist():
                cand_ans_rows.append(a0 + h)
    cand_uids = sorted({int(row_uid[r]) for r in cand_ans_rows})
    uid_ck_map: dict[int, str] = {}
    if cand_uids:
        for u, ck in zip(cand_uids, fast_chem.batch_competition_keys([unique_smiles[u] for u in cand_uids], n_threads=n_w)):
            if ck:
                uid_ck_map[u] = ck
    is_ans_all = np.zeros(tot_rows, dtype=bool)
    for r in cand_ans_rows:
        ck = uid_ck_map.get(int(row_uid[r]), "")
        if ck and ck in q_acc[int(row_q[r])]:
            is_ans_all[r] = True
    uid_ck = [uid_ck_map.get(u, "") for u in range(len(unique_smiles))]

    e4, h1, st = C.score_candidates_ens4_h1(
        unique_smiles, row_q, row_uid, bundle["ens4"], bundle["q_h1_logits"],
        torch_threads=int(args.torch_threads),
    )

    np.savez_compressed(
        OUT_DIR / "u1_u2_crossterm_scored_pool.npz",
        row_q=row_q, row_uid=row_uid, row_fk=row_fk, row_ppm=row_ppm,
        fl_pos_3a=fl_pos_3a, fl_pos_3b=fl_pos_3b, fl_m35_3a=fl_m35_3a, fl_m35_3b=fl_m35_3b,
        lo_3a=lo_3a, lo_3b=lo_3b, np_3a=np_3a, np_3b=np_3b,
        npar_pos_3a=npar_pos_3a, npar_pos_3b=npar_pos_3b,
        npar_m35_3a=npar_m35_3a, npar_m35_3b=npar_m35_3b,
        raw_ens4_ckpt=e4, raw_h1=h1, is_ans_all=is_ans_all,
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"uid": np.arange(len(unique_smiles), dtype=np.int32), "smiles": unique_smiles, "comp_key": uid_ck}), preserve_index=False),
        OUT_DIR / "u1_u2_crossterm_unique_smiles.parquet",
        compression="zstd",
    )
    C.log(f"U1xU2 cross-term DONE in {time.time() - t0:.1f}s (answer rows={int(is_ans_all.sum())}, score_s={st['score_wall_s']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
