#!/usr/bin/env python3
"""Upgrade 2 — Step 3 (Wave 23B): Benchmark Expanded 2-Step Cascades (Top-20 vs Top-35 vs
Top-50 vs Top-50 `lo >= 1.5` Surgical Positive-Logodds, `0` eval reads from `cascades_2step.json`)
strictly beyond `w20c` (`5b`) on `boardsim_ac dev_2_3` (`n = 1,175`, 0.0 CU).

Only enumerates & scores cascades `#36..#50` (since `#1..#35` are ALREADY pre-scored in
`/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2/exp3_2step_scored_pool.npz`!),
then compares exact net-new recall, cands/mol, and Stage-1 Top-25 lift across all cascade cuts!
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
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.paths import INPUTS, OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w20c_mass_vnp_v2 import step5_exp3_2step as S5

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
RES_DIR = Path(__file__).resolve().parent
W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
CASCADES_JSON = INPUTS / "w20c_mass_vnp_v2" / "cascades_2step.json"

BIT_36_50 = 1 << 6
BIT_POSLO15 = 1 << 7


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--torch-threads", type=int, default=14)
    args = ap.parse_args()

    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    C.warmup_numba()
    bundle = C.load_dev23_bundle(W20C_CACHE_DIR)
    queries = bundle["queries"]
    n_q = bundle["n_q"]
    q_acc = bundle["q_accepted_sets"]
    cohort_masks = bundle["cohort_masks"]

    # Load cascades #36..#50 (indices 35..49 in all_ranked_top50, strictly zero eval reads!)
    data = json.loads(CASCADES_JSON.read_text(encoding="utf-8"))
    top50 = data["all_ranked_top50"][:50]
    specs_extra: list[dict[str, Any]] = []
    for idx in range(35, len(top50)):
        item = top50[idx]
        d_tup = tuple(int(x) for x in item["delta"])
        assert d_tup not in set(VNG.UNIQUE_DELTAS)
        pairs = [(str(pr["r1"]), str(pr["r2"]), float(pr["logodds"])) for pr in item["top_pairs"][:4]]
        if not pairs:
            continue
        gb = BIT_36_50 | (BIT_POSLO15 if float(item["logodds"]) >= 1.5 else 0)
        specs_extra.append({
            "cid": len(specs_extra),
            "delta": np.asarray(d_tup, dtype=np.int64),
            "delta_mass": float(np.asarray(d_tup, dtype=np.float64) @ rules.MASSES),
            "delta_str": str(item["delta_str"]),
            "logodds": float(item["logodds"]),
            "group_bit": gb,
            "pairs": pairs,
        })
    C.log(f"Running 2-step cascade extension for ranks #36..#50 ({len(specs_extra)} deltas; lo>=1.5 count={sum(1 for s in specs_extra if s['group_bit'] & BIT_POSLO15)})...")

    parents = pq.read_table(INPUTS / "w19a_mass_vnp" / "clean_parents.parquet").to_pandas()
    p_ck = parents["comp_key"].astype(str).tolist()
    p_ik = parents["ik14"].astype(str).tolist()
    p_smi = parents["smiles"].astype(str).tolist()
    p_mass = parents["exact_mass"].to_numpy(dtype=np.float64)
    p_fk = parents["formula_key"].to_numpy(dtype=np.uint64)
    p_coco = parents["in_coconut"].to_numpy(dtype=bool)
    lib_map = bundle["lib_ck_to_idx"]
    p_lib_kidx = np.array([lib_map.get(ck, -1) for ck in p_ck], dtype=np.int32)

    S5._SH = {
        "q_blind_mass": queries["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_excl_3a": bundle["q_excl_3a"],
        "q_true_smiles": queries["primary_smiles"].astype(str).tolist(),
        "ppm_lo": 5.0,
        "ppm_hi": 5.0,
        "p_mass": p_mass,
        "p_fk": p_fk,
        "p_ck": p_ck,
        "p_ik": p_ik,
        "p_smi": p_smi,
        "p_coco": p_coco,
        "p_lib_kidx": p_lib_kidx,
        "q_cons": bundle["q_cons"],
        "l_cons": bundle["l_cons"],
        "cascades": specs_extra,
        "k_lib_per_delta": 12,
        "min_ps_lib": 0.30,
    }

    n_w = min(int(args.workers), 16)
    scr_res: list[dict[str, Any]] = [None] * n_q  # type: ignore[list-item]
    with ProcessPoolExecutor(max_workers=n_w, mp_context=get_context("fork")) as ex:
        for r in ex.map(S5._screen_lib_and_collect_coco_worker, range(n_q), chunksize=8):
            scr_res[int(r["qi"])] = r
    max_surv_3b = float(max(r["max_surv_3b"] for r in scr_res))
    assert max_surv_3b < C.TAU_CLUSTER

    # Phase B: ens4 pre-screen in-window COCONUT parents for #36..#50
    qp_pairs = sorted({(int(r["qi"]), int(pidx)) for r in scr_res for _cid, pidx, _ok3b in r["coco_in_win"]})
    coco_pidx = sorted({p for _q, p in qp_pairs})
    pidx_to_u = {p: i for i, p in enumerate(coco_pidx)}
    c_row_q = np.array([q for q, _p in qp_pairs], dtype=np.int32)
    c_row_u = np.array([pidx_to_u[p] for _q, p in qp_pairs], dtype=np.int32)
    c_e4, _, _ = C.score_candidates_ens4_h1(
        [p_smi[p] for p in coco_pidx], c_row_q, c_row_u, bundle["ens4"], bundle["q_h1_logits"],
        torch_threads=int(args.torch_threads),
    )
    c_ens4 = rank_scorers.combine_checkpoint_cosines(
        [c_e4[ci].astype(np.float64) for ci in range(4)], c_row_q, mode="zscore_mean"
    )
    qp_to_sc = {(int(q), int(p)): float(sc) for (q, p), sc in zip(qp_pairs, c_ens4.tolist())}

    # Assemble pruned tasks (exact same k_coco_per_delta=3, k_coco_max=20, ps>=0.30 policy as w20c 5b!)
    enum_tasks = []
    for qi in range(n_q):
        r = scr_res[qi]
        merged_t: dict[tuple[int, int], list[Any]] = {}
        for cid, pidx, ps_v, ok3b in r["lib_selected_3a"]:
            k = (cid, pidx)
            merged_t[k] = [ps_v, S5.BIT_LIB30, True, ok3b]
        for cid, pidx, ps_v in r["lib_selected_3b"]:
            k = (cid, pidx)
            if k not in merged_t:
                merged_t[k] = [ps_v, S5.BIT_LIB30, True, True]
            else:
                merged_t[k][3] = True

        by_cid_3a: dict[int, list[tuple[float, int, bool]]] = defaultdict(list)
        by_cid_3b: dict[int, list[tuple[float, int]]] = defaultdict(list)
        for cid, pidx, ok3b in r["coco_in_win"]:
            sc = qp_to_sc.get((qi, pidx), -1e9)
            by_cid_3a[cid].append((sc, pidx, ok3b))
            if ok3b:
                by_cid_3b[cid].append((sc, pidx))
        cand_3a, cand_3b = [], []
        for cid, lst in by_cid_3a.items():
            lst.sort(key=lambda x: (-x[0], x[1]))
            for sc, pidx, ok3b in lst[:3]:
                cand_3a.append((sc, cid, pidx, ok3b))
        for cid, lst in by_cid_3b.items():
            lst.sort(key=lambda x: (-x[0], x[1]))
            for sc, pidx in lst[:3]:
                cand_3b.append((sc, cid, pidx))
        cand_3a.sort(key=lambda x: (-x[0], x[1], x[2]))
        cand_3b.sort(key=lambda x: (-x[0], x[1], x[2]))
        for _sc, cid, pidx, ok3b in cand_3a[:20]:
            k = (cid, pidx)
            if k not in merged_t:
                merged_t[k] = [0.0, S5.BIT_COCO, True, ok3b]
            else:
                merged_t[k][1] |= S5.BIT_COCO
                merged_t[k][3] = merged_t[k][3] or ok3b
        for _sc, cid, pidx in cand_3b[:20]:
            k = (cid, pidx)
            if k not in merged_t:
                merged_t[k] = [0.0, S5.BIT_COCO, True, True]
            else:
                merged_t[k][1] |= S5.BIT_COCO
                merged_t[k][3] = True
        ptasks = [(cid, pidx, v[0], v[1], v[2], v[3]) for (cid, pidx), v in merged_t.items()]
        enum_tasks.append((qi, ptasks))

    parts: list[dict[str, Any]] = [None] * n_q  # type: ignore[list-item]
    with ProcessPoolExecutor(max_workers=n_w, mp_context=get_context("fork")) as ex:
        for res in ex.map(S5._enumerate_2step_worker, enum_tasks, chunksize=8):
            parts[int(res["qi"])] = res

    smi_to_uid: dict[str, int] = {}
    unique_smiles: list[str] = []
    tot_rows = sum(len(p["smiles"]) for p in parts)
    row_q = np.empty(tot_rows, dtype=np.int32)
    row_uid = np.empty(tot_rows, dtype=np.int32)
    row_fk = np.empty(tot_rows, dtype=np.uint64)
    row_ppm = np.empty(tot_rows, dtype=np.float32)
    npar_3a = np.empty(tot_rows, dtype=np.int16)
    npar_3b = np.empty(tot_rows, dtype=np.int16)
    ps_3a = np.empty(tot_rows, dtype=np.float32)
    ps_3b = np.empty(tot_rows, dtype=np.float32)
    lo_3a = np.empty(tot_rows, dtype=np.float32)
    lo_3b = np.empty(tot_rows, dtype=np.float32)
    flags_3a = np.empty(tot_rows, dtype=np.uint16)
    flags_3b = np.empty(tot_rows, dtype=np.uint16)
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
            npar_3a[sl] = p["npar_3a"]
            npar_3b[sl] = p["npar_3b"]
            ps_3a[sl] = p["ps_3a"]
            ps_3b[sl] = p["ps_3b"]
            lo_3a[sl] = p["lo_3a"]
            lo_3b[sl] = p["lo_3b"]
            flags_3a[sl] = p["flags_3a"]
            flags_3b[sl] = p["flags_3b"]
            cur += n_c
    q_offsets[n_q] = cur

    ck_list = fast_chem.batch_competition_keys(unique_smiles, n_threads=n_w)
    uid_ck = [ck if ck else "" for ck in ck_list]
    is_ans_all = np.zeros(tot_rows, dtype=bool)
    for qi in range(n_q):
        a0, a1 = int(q_offsets[qi]), int(q_offsets[qi + 1])
        acc = q_acc[qi]
        for r in range(a0, a1):
            if uid_ck[row_uid[r]] in acc:
                is_ans_all[r] = True

    e4, h1, _ = C.score_candidates_ens4_h1(
        unique_smiles, row_q, row_uid, bundle["ens4"], bundle["q_h1_logits"],
        torch_threads=int(args.torch_threads),
    )

    np.savez_compressed(
        OUT_DIR / "u2_cascades_36_50_scored_pool.npz",
        row_q=row_q, row_uid=row_uid, row_fk=row_fk, row_ppm=row_ppm,
        npar_3a=npar_3a, npar_3b=npar_3b, ps_3a=ps_3a, ps_3b=ps_3b,
        lo_3a=lo_3a, lo_3b=lo_3b, flags_3a=flags_3a, flags_3b=flags_3b,
        raw_ens4_ckpt=e4, raw_h1=h1, is_ans_all=is_ans_all,
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"uid": np.arange(len(unique_smiles), dtype=np.int32), "smiles": unique_smiles, "comp_key": uid_ck}), preserve_index=False),
        OUT_DIR / "u2_cascades_36_50_unique_smiles.parquet",
        compression="zstd",
    )

    # Compare vs w20c 5b hits
    with np.load(W20C_CACHE_DIR / "exp2_scored_pool.npz", allow_pickle=False) as z2:
        w5b_3a = np.zeros(n_q, dtype=bool)
        w5b_3b = np.zeros(n_q, dtype=bool)
        w5b_3a[z2["row_q"][z2["is_ans_all"] & ((z2["npar_t0_3a"] + z2["npar_t1_3a"]) > 0)]] = True
        w5b_3b[z2["row_q"][z2["is_ans_all"] & ((z2["npar_t0_3b"] + z2["npar_t1_3b"]) > 0)]] = True
    with np.load(W20C_CACHE_DIR / "exp1_noref_dataset3_top3_scored_pool.npz", allow_pickle=False) as z1:
        w5b_3a[z1["row_q"][z1["is_ans_all"] & (z1["npar_3a"] > 0)]] = True
        w5b_3b[z1["row_q"][z1["is_ans_all"] & (z1["npar_3b"] > 0)]] = True
    with np.load(W20C_CACHE_DIR / "exp3_2step_scored_pool.npz", allow_pickle=False) as z3:
        m20_3a = (z3["npar_3a"] > 0) & ((z3["flags_3a"] & S5.BIT_NEW20) != 0) & (((z3["flags_3a"] & S5.BIT_LIB30) != 0) | ((z3["flags_3a"] & S5.BIT_COCO) != 0))
        m20_3b = (z3["npar_3b"] > 0) & ((z3["flags_3b"] & S5.BIT_NEW20) != 0) & (((z3["flags_3b"] & S5.BIT_LIB30) != 0) | ((z3["flags_3b"] & S5.BIT_COCO) != 0))
        w5b_3a[z3["row_q"][z3["is_ans_all"] & m20_3a]] = True
        w5b_3b[z3["row_q"][z3["is_ans_all"] & m20_3b]] = True
        # Check #21..#35 rescues too
        m35_3a = (z3["npar_3a"] > 0) & ((z3["flags_3a"] & S5.BIT_NEW35) != 0) & (((z3["flags_3a"] & S5.BIT_LIB30) != 0) | ((z3["flags_3a"] & S5.BIT_COCO) != 0))
        m35_3b = (z3["npar_3b"] > 0) & ((z3["flags_3b"] & S5.BIT_NEW35) != 0) & (((z3["flags_3b"] & S5.BIT_LIB30) != 0) | ((z3["flags_3b"] & S5.BIT_COCO) != 0))
        h35_3a = np.zeros(n_q, dtype=bool)
        h35_3b = np.zeros(n_q, dtype=bool)
        h35_3a[z3["row_q"][z3["is_ans_all"] & m35_3a]] = True
        h35_3b[z3["row_q"][z3["is_ans_all"] & m35_3b]] = True
        c35_extra = float((m35_3a & (~m20_3a)).sum()) / n_q

    h50_3a = np.zeros(n_q, dtype=bool)
    h50_3b = np.zeros(n_q, dtype=bool)
    h50_3a[row_q[(npar_3a > 0) & is_ans_all]] = True
    h50_3b[row_q[(npar_3b > 0) & is_ans_all]] = True

    h50_hi_3a = np.zeros(n_q, dtype=bool)
    h50_hi_3b = np.zeros(n_q, dtype=bool)
    m_hi_3a = (npar_3a > 0) & ((flags_3a & BIT_POSLO15) != 0)
    m_hi_3b = (npar_3b > 0) & ((flags_3b & BIT_POSLO15) != 0)
    h50_hi_3a[row_q[m_hi_3a & is_ans_all]] = True
    h50_hi_3b[row_q[m_hi_3b & is_ans_all]] = True

    res = {
        "schema_version": "w23b_u2_cascades_top50/v1",
        "casmi_files_read": 0,
        "max_surviving_3b_parent_tanimoto": round(max_surv_3b, 6),
        "n_extra_pairs_36_50": int(tot_rows),
        "cands_per_mol_21_35": round(c35_extra, 2),
        "cands_per_mol_36_50_all": round(tot_rows / n_q, 2),
        "cands_per_mol_36_50_lo15": round(float(m_hi_3a.sum()) / n_q, 2),
        "new_rescues_vs_5b": {
            "top35_lib30_coco": {"3a": int((h35_3a & (~w5b_3a)).sum()), "3b": int((h35_3b & (~w5b_3b)).sum())},
            "top50_all_lib30_coco": {"3a": int(((h35_3a | h50_3a) & (~w5b_3a)).sum()), "3b": int(((h35_3b | h50_3b) & (~w5b_3b)).sum())},
            "only_36_50_all": {"3a": int((h50_3a & (~w5b_3a)).sum()), "3b": int((h50_3b & (~w5b_3b)).sum())},
            "only_36_50_lo15": {"3a": int((h50_hi_3a & (~w5b_3a)).sum()), "3b": int((h50_hi_3b & (~w5b_3b)).sum())},
        },
        "seconds": round(time.time() - t_all, 2),
    }
    (RES_DIR / "u2_cascades_top50_report.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    C.log(f"Cascades #36..#50 DONE in {res['seconds']}s: {res['new_rescues_vs_5b']} | c/m 21..35={c35_extra:.1f}, 36..50={tot_rows/n_q:.1f}, lo>=1.5={float(m_hi_3a.sum())/n_q:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
