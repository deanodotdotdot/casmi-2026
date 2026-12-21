#!/usr/bin/env python3
"""0-CU Relative Coverage & Arm B Relative-Count Audit across dev04_cube (Wave 18 Class 2A Exp 3).

Measures exact relative coverage jump across dev04_cube (Enveda 168, TIMS Bench 17, Public NP 844, GNPS 2,341;
strictly is_dev04 == True, folds 0-4, ZERO CASMI / sealed_1_3 / external_check):
  - Baseline: shipped combined.parquet (ref_structs_v1 + Reference + ref_meta)
  - Arm A1:   combined ∪ metasci_clean ∪ extlib_gapfill_0iso (strict non-self + shortlist + hide_noref excl.)
  - Arm A2:   Arm A1 + coconut_glacier_parents (839k predicted spectra = 419,506 pos+neg structures) under:
                * backfill_only_missing (n_real == 0)
                * backfill_slots_only   (n_real < 8)
                * backfill_below_t060   (max_T_real < 0.60 or n_real < 8)
                * union_top8            (global top-8 by Tanimoto)
  - TIMS Bench slip molecule ev-054ce0e8ddfa13d8 (and answer SKOLRLSBMUGVOY) detailed breakdown.
  - Arm B unique retrieved measured relative count (T >= 0.45, top-8, pos/neg split) for GLACIER v2 residual transfer.
"""
from __future__ import annotations

import json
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

import numpy as np
import pandas as pd

from pipeline.evaluation import orthogonal_scorecard as OS
from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import retrieval as R
from pipeline.results.w18_c2a_anacross_simrel import common_w18 as W

OUT_DIR = Path(__file__).resolve().parent
N_PROC = 4


def _summarize_metrics(
    n_rel: np.ndarray,
    max_t: np.ndarray,
    n_ext: np.ndarray | None = None,
    n_coco: np.ndarray | None = None,
) -> dict[str, Any]:
    n = int(len(n_rel))
    if n == 0:
        return {"n": 0}
    has_rel = n_rel > 0
    out: dict[str, Any] = {
        "n_rows": n,
        "zero_rel_rate": round(float((~has_rel).mean()), 5),
        "cov_ge1": round(float(has_rel.mean()), 5),
        "mean_n_rel_cap8": round(float(np.minimum(n_rel, 8).mean()), 4),
        "max_t_ge_050": round(float((max_t >= 0.50).mean()), 5),
        "max_t_ge_060": round(float((max_t >= 0.60).mean()), 5),
        "max_t_ge_070": round(float((max_t >= 0.70).mean()), 5),
        "median_max_t_all": round(float(np.median(max_t)), 5),
        "mean_max_t_all": round(float(np.mean(max_t)), 5),
        "median_max_t_covered": round(float(np.median(max_t[has_rel])), 5) if has_rel.any() else 0.0,
    }
    tot_slots = int(np.minimum(n_rel, 8).sum())
    if n_ext is not None:
        out["frac_top8_slots_new_extlib"] = round(float(n_ext.sum() / max(tot_slots, 1)), 5)
    if n_coco is not None:
        out["frac_top8_slots_coconut_g2"] = round(float(n_coco.sum() / max(tot_slots, 1)), 5)
        out["frac_rows_using_ge1_coconut"] = round(float((n_coco > 0).mean()), 5)
    return out


def main() -> None:
    t0 = time.time()
    man = W.make_manifest()
    W.log("Loading pools (base, Arm A1 real+extlib, Arm A2 COCONUT-839k GLACIER v2)...")
    pools = W.load_real_and_extlib_pools(man, n_proc=N_PROC)
    coco = W.CoconutGlacierPool.load(man, pools["rs_ext"], n_proc=N_PROC)

    W.log("Loading read-time filtered dev04_cube molecules and shortlist...")
    mols, cands = W.load_dev04_molecules_and_shortlist(man)
    mols_by_ds: dict[str, set[str]] = {}
    for ds, mid in zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)):
        mols_by_ds.setdefault(ds, set()).add(mid)
    hides_pos, hides_keys = W.load_hides_dev04(man, pools["ref"], mols_by_ds, mode="noref")
    qspecs_map = W.load_query_spectra_dev04(man, mols_by_ds)

    # Compute stereo-free chemistry for all unique shortlisted SMILES
    uniq_smi = sorted(set(cands["smiles"].dropna().astype(str)))
    W.log(f"Computing stereo-free chemistry for {len(uniq_smi):,} unique shortlisted SMILES...")
    recs = C.parallel_chem(uniq_smi, processes=N_PROC, include_smiles=True)
    smi_to_rec = {s: r for s, r in zip(uniq_smi, recs) if r is not None}
    rec_of: dict[str, dict] = {}
    for r in smi_to_rec.values():
        rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = C.ChemTable([rec_of[s] for s in node_smiles])
    cands["node"] = np.array(
        [node_of[smi_to_rec[s]["smiles"]] if s in smi_to_rec else -1 for s in cands["smiles"].astype(str)],
        np.int64,
    )
    W.log(f"Shortlist: {len(cands):,} rows across {cands.groupby(['dataset','molecule_id']).ngroups:,} mols -> {len(node_smiles):,} stereo-free nodes")

    rs_base = pools["rs_base"]
    rsp_base = pools["rsp_base"]
    kidx_base = pools["ref_kidx_base"]
    allow_base = pools["allowed_base"]

    rs_ext = pools["rs_ext"]
    rsp_ext = pools["rsp_ext"]
    kidx_ext = pools["ref_kidx_ext"]
    allow_ext = pools["allowed_ext"]
    n_base_structs = len(rs_base)

    # Precompute usable visibility caches for fast resolution
    n_base_vis_k = np.diff(np.r_[0, np.cumsum(rsp_base.sign != 0)][rsp_base.key_start])
    n_vis_base = np.where(kidx_base >= 0, n_base_vis_k[np.maximum(kidx_base, 0)], 0).astype(np.int32)
    n_vis_ext = np.zeros(len(rs_ext), np.int32)
    for i, k in enumerate(kidx_ext):
        if k >= 0:
            c0 = int(n_base_vis_k[k]) if k < rsp_ext.n_base_keys else 0
            pe = rsp_ext.extra_by_kidx.get(int(k))
            n_vis_ext[i] = c0 + (len(pe) if pe is not None else 0)

    # Audit arrays per shortlisted candidate row (only rows with readable node & molecule with >=1 query spectrum)
    n_rows = len(cands)
    valid_row = np.zeros(n_rows, bool)
    row_ds = cands["dataset"].astype(str).to_numpy()
    row_ans = cands["is_answer"].to_numpy(dtype=bool)

    arms = ("base_combined", "arm_a1_extlib", "arm_a2_bf_missing", "arm_a2_bf_slots", "arm_a2_bf_t060", "arm_a2_union_top8")
    n_rel_arr = {a: np.zeros(n_rows, np.int16) for a in arms}
    max_t_arr = {a: np.zeros(n_rows, np.float32) for a in arms}
    n_ext_arr = {a: np.zeros(n_rows, np.int16) for a in arms}
    n_coco_arr = {a: np.zeros(n_rows, np.int16) for a in arms}

    # Track Arm B unique retrieved measured relatives (T >= 0.45, top-8, from Arm A1 real+extlib & base)
    arm_b_rel_rows_base_t45: set[int] = set()
    arm_b_rel_rows_ext_t45: set[int] = set()
    arm_b_rel_rows_base_t45_pos: set[int] = set()
    arm_b_rel_rows_base_t45_neg: set[int] = set()
    arm_b_rel_rows_base_t35: set[int] = set()

    # Leak/hide check counters
    n_hide_keys_in_ext = 0
    n_hide_keys_in_coco = 0
    ext_key_set = set(rs_ext.keys[n_base_structs:].astype(str))
    coco_key_set = set(coco.rs.keys.astype(str)) | set(coco.rs.ik14.astype(str))
    for hk in hides_keys.values():
        if hk & ext_key_set:
            n_hide_keys_in_ext += 1
        if hk & coco_key_set:
            n_hide_keys_in_coco += 1

    # TIMS Bench slip detail
    slip_detail: dict[str, Any] = {}
    empty = np.zeros(0, np.int64)

    t_search = time.time()
    n_mols = cands.groupby(["dataset", "molecule_id"], sort=False).ngroups
    for m_i, ((ds, mid), g) in enumerate(cands.groupby(["dataset", "molecule_id"], sort=False), 1):
        if m_i % 500 == 0:
            W.log(f"  Audited {m_i:,}/{n_mols:,} mols ({time.time() - t_search:.1f}s)...")
        ds_s, mid_s = str(ds), str(mid)
        specs = qspecs_map.get((ds_s, mid_s), [])
        if not specs:
            continue
        q_pols = {int(s["polarity"]) for s in specs}
        row_idx = g.index.to_numpy(dtype=np.int64)
        nn = g["node"].to_numpy(dtype=np.int64)
        ok_n = nn >= 0
        if not ok_n.any():
            continue
        uniq_nodes = sorted(set(nn[ok_n].tolist()))
        u_arr = np.asarray(uniq_nodes, np.int64)
        node_to_u = {n: idx for idx, n in enumerate(uniq_nodes)}

        excl_base = frozenset({str(k) for k in g["key"].astype(str) if k} | {nc.ik14[n] for n in uniq_nodes if nc.ik14[n]})
        h_keys = hides_keys.get((ds_s, mid_s), frozenset())
        excl_ext = excl_base | h_keys
        hidden = hides_pos.get((ds_s, mid_s), empty)
        hid_k_base = set(np.unique(rsp_base.spec_key[hidden]).tolist()) if len(hidden) else set()

        mass_u = np.where(nc.ok[u_arr], nc.mass[u_arr], np.nan)
        fp_u = nc.fp["fp2"][u_arr]

        # 1. Baseline search (combined.parquet)
        al_b = allow_base.copy()
        al_b[rs_base.rows_of_names(excl_base)] = False
        ids_b = np.array([rs_base.identity_codes(nc.ik14[n]) for n in u_arr], np.int64).reshape(len(u_arr), -1)
        rb, tb = R.struct_topm(rs_base, fp_u, mass_u, ids_b, al_b, m=C.N_STORE, threads=N_PROC)

        # 2. Arm A1 search (combined ∪ metasci ∪ extlib_gapfill_0iso)
        al_e = allow_ext.copy()
        al_e[rs_ext.rows_of_names(excl_ext)] = False
        ids_e = np.array([rs_ext.identity_codes(nc.ik14[n]) for n in u_arr], np.int64).reshape(len(u_arr), -1)
        re, te = R.struct_topm(rs_ext, fp_u, mass_u, ids_e, al_e, m=C.N_STORE, threads=N_PROC)

        # 3. COCONUT-839k GLACIER v2 search
        al_c = coco.allowed.copy()
        al_c[coco.rs.rows_of_names(excl_ext)] = False
        ids_c = np.array([coco.rs.identity_codes(nc.ik14[n]) for n in u_arr], np.int64).reshape(len(u_arr), -1)
        rc, tc = R.struct_topm(coco.rs, fp_u, mass_u, ids_c, al_c, m=C.N_STORE, threads=N_PROC)

        # Per unique node compute exact top-8 stats for each arm
        u_stats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
            a: (
                np.zeros(len(u_arr), np.int16),
                np.zeros(len(u_arr), np.float32),
                np.zeros(len(u_arr), np.int16),
                np.zeros(len(u_arr), np.int16),
            )
            for a in arms
        }

        for ui in range(len(u_arr)):
            # Resolve visible baseline relatives
            b_vis: list[tuple[float, int]] = []
            for r_val, t_val in zip(rb[ui], tb[ui]):
                if r_val < 0:
                    continue
                r_int = int(r_val)
                k = int(kidx_base[r_int])
                vis = rsp_base.n_visible(k, hidden) if (hid_k_base and k in hid_k_base) else int(n_vis_base[r_int])
                if vis > 0:
                    b_vis.append((float(t_val), r_int))
            b_top8 = b_vis[:8]
            u_stats["base_combined"][0][ui] = len(b_top8)
            u_stats["base_combined"][1][ui] = b_top8[0][0] if b_top8 else 0.0

            # Track Arm B relatives (from base)
            for t_val, r_int in b_top8:
                arm_b_rel_rows_base_t35.add(r_int)
                if t_val >= 0.45:
                    arm_b_rel_rows_base_t45.add(r_int)
                    if 1 in q_pols or 0 in q_pols:
                        arm_b_rel_rows_base_t45_pos.add(r_int)
                    if 2 in q_pols:
                        arm_b_rel_rows_base_t45_neg.add(r_int)

            # Resolve visible Arm A1 relatives
            e_vis: list[tuple[float, int, bool]] = []
            for r_val, t_val in zip(re[ui], te[ui]):
                if r_val < 0:
                    continue
                r_int = int(r_val)
                k = int(kidx_ext[r_int])
                vis = rsp_ext.n_visible(k, hidden) if (hid_k_base and k in hid_k_base) else int(n_vis_ext[r_int])
                if vis > 0:
                    e_vis.append((float(t_val), r_int, r_int >= n_base_structs))
            e_top8 = e_vis[:8]
            u_stats["arm_a1_extlib"][0][ui] = len(e_top8)
            u_stats["arm_a1_extlib"][1][ui] = e_top8[0][0] if e_top8 else 0.0
            u_stats["arm_a1_extlib"][2][ui] = sum(1 for _, _, is_new in e_top8 if is_new)
            for t_val, r_int, _ in e_top8:
                if t_val >= 0.45:
                    arm_b_rel_rows_ext_t45.add(r_int)

            # COCONUT relatives (all have pos & neg predicted spectra)
            c_vis: list[tuple[float, int]] = [(float(t_val), int(r_val)) for r_val, t_val in zip(rc[ui], tc[ui]) if r_val >= 0]

            # Arm A2 policy 1: backfill_only_missing
            if len(e_vis) == 0:
                p1 = [(t, False, True) for t, _ in c_vis[:8]]
            else:
                p1 = [(t, is_new, False) for t, _, is_new in e_top8]
            u_stats["arm_a2_bf_missing"][0][ui] = len(p1)
            u_stats["arm_a2_bf_missing"][1][ui] = max((x[0] for x in p1), default=0.0)
            u_stats["arm_a2_bf_missing"][2][ui] = sum(1 for x in p1 if x[1])
            u_stats["arm_a2_bf_missing"][3][ui] = sum(1 for x in p1 if x[2])

            # Arm A2 policy 2: backfill_slots_only
            p2 = [(t, is_new, False) for t, _, is_new in e_top8]
            if len(p2) < 8:
                p2 += [(t, False, True) for t, _ in c_vis[: 8 - len(p2)]]
            u_stats["arm_a2_bf_slots"][0][ui] = len(p2)
            u_stats["arm_a2_bf_slots"][1][ui] = max((x[0] for x in p2), default=0.0)
            u_stats["arm_a2_bf_slots"][2][ui] = sum(1 for x in p2 if x[1])
            u_stats["arm_a2_bf_slots"][3][ui] = sum(1 for x in p2 if x[2])

            # Arm A2 policy 3: backfill_below_t060
            max_te = e_top8[0][0] if e_top8 else 0.0
            if max_te >= 0.60:
                p3 = p2
            else:
                merged = [(t, 0, is_new, False) for t, _, is_new in e_vis] + [(t, 1, False, True) for t, _ in c_vis]
                merged.sort(key=lambda x: (-x[0], x[1]))
                p3 = [(x[0], x[2], x[3]) for x in merged[:8]]
            u_stats["arm_a2_bf_t060"][0][ui] = len(p3)
            u_stats["arm_a2_bf_t060"][1][ui] = max((x[0] for x in p3), default=0.0)
            u_stats["arm_a2_bf_t060"][2][ui] = sum(1 for x in p3 if x[1])
            u_stats["arm_a2_bf_t060"][3][ui] = sum(1 for x in p3 if x[2])

            # Arm A2 policy 4: union_top8
            merged_u = [(t, 0, is_new, False) for t, _, is_new in e_vis] + [(t, 1, False, True) for t, _ in c_vis]
            merged_u.sort(key=lambda x: (-x[0], x[1]))
            p4 = [(x[0], x[2], x[3]) for x in merged_u[:8]]
            u_stats["arm_a2_union_top8"][0][ui] = len(p4)
            u_stats["arm_a2_union_top8"][1][ui] = max((x[0] for x in p4), default=0.0)
            u_stats["arm_a2_union_top8"][2][ui] = sum(1 for x in p4 if x[1])
            u_stats["arm_a2_union_top8"][3][ui] = sum(1 for x in p4 if x[2])

            # Capture TIMS Bench slip answer detail
            if mid_s == "ev-054ce0e8ddfa13d8":
                ans_rows = g[g["is_answer"].astype(bool)]
                if len(ans_rows) and int(ans_rows["node"].iloc[0]) == int(u_arr[ui]):
                    slip_detail["answer_key"] = str(ans_rows["key"].iloc[0])
                    slip_detail["base_top8_T"] = [round(x[0], 4) for x in b_top8]
                    slip_detail["ext_top8_T"] = [round(x[0], 4) for x in e_top8]
                    slip_detail["coco_top8_T"] = [round(x[0], 4) for x in c_vis[:8]]
                    slip_detail["coco_top8_keys"] = [str(coco.rs.keys[x[1]]) for x in c_vis[:8]]

        # Scatter unique node stats back to shortlisted rows
        for r_i, n_val in zip(row_idx, nn):
            if n_val < 0:
                continue
            valid_row[r_i] = True
            ui = node_to_u[int(n_val)]
            for a in arms:
                n_rel_arr[a][r_i] = u_stats[a][0][ui]
                max_t_arr[a][r_i] = u_stats[a][1][ui]
                n_ext_arr[a][r_i] = u_stats[a][2][ui]
                n_coco_arr[a][r_i] = u_stats[a][3][ui]

        if mid_s == "ev-054ce0e8ddfa13d8":
            sel = row_idx[ok_n]
            slip_detail["n_valid_candidates"] = int(len(sel))
            slip_detail["shortlist_summary"] = {
                a: _summarize_metrics(n_rel_arr[a][sel], max_t_arr[a][sel], n_ext_arr[a][sel], n_coco_arr[a][sel])
                for a in arms
            }

    # Aggregate per dataset (all shortlisted rows + answer rows)
    ds_slices = {
        "enveda_0_4": valid_row & (row_ds == "enveda_natural_products"),
        "timsbench": valid_row & (row_ds == "timsbench_plant_standards"),
        "public_np_0_4": valid_row & (row_ds == "public_natural_products"),
        "np_0_4": valid_row & np.isin(row_ds, ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"]),
        "gnps_0_4": valid_row & (row_ds == "gnps_timstof_stress"),
        "dev04_all": valid_row,
    }
    results_all: dict[str, Any] = {}
    results_ans: dict[str, Any] = {}
    for dname, mask in ds_slices.items():
        results_all[dname] = {
            a: _summarize_metrics(n_rel_arr[a][mask], max_t_arr[a][mask], n_ext_arr[a][mask], n_coco_arr[a][mask])
            for a in arms
        }
        amask = mask & row_ans
        results_ans[dname] = {
            a: _summarize_metrics(n_rel_arr[a][amask], max_t_arr[a][amask], n_ext_arr[a][amask], n_coco_arr[a][amask])
            for a in arms
        }

    # Pretty summary table to stdout
    W.log("=== 0-CU COVERAGE AUDIT SUMMARY (ALL SHORTLISTED CANDIDATES) ===")
    for dname in ("enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "gnps_0_4", "dev04_all"):
        W.log(f"\nDataset: {dname} (rows={results_all[dname]['base_combined']['n_rows']:,})")
        for a in arms:
            m = results_all[dname][a]
            W.log(
                f"  {a:20s} | zero_rel={m['zero_rel_rate']*100:5.2f}% | "
                f"T>=0.50={m['max_t_ge_050']*100:5.2f}% | T>=0.60={m['max_t_ge_060']*100:5.2f}% | "
                f"T>=0.70={m['max_t_ge_070']*100:5.2f}% | medT={m['median_max_t_all']:.4f} | "
                f"meanN={m['mean_n_rel_cap8']:.2f} | ext={m['frac_top8_slots_new_extlib']*100:4.2f}% | "
                f"coco={m['frac_top8_slots_coconut_g2']*100:5.2f}%"
            )

    W.log("\n=== ANSWER-ONLY COVERAGE (np_0_4 & enveda_0_4 & timsbench) ===")
    for dname in ("enveda_0_4", "timsbench", "np_0_4", "dev04_all"):
        W.log(f"  [{dname} answers n={results_ans[dname]['base_combined']['n_rows']}]")
        for a in arms:
            m = results_ans[dname][a]
            W.log(
                f"    {a:20s} | zero_rel={m['zero_rel_rate']*100:5.2f}% | "
                f"T>=0.60={m['max_t_ge_060']*100:5.2f}% | T>=0.70={m['max_t_ge_070']*100:5.2f}% | "
                f"medT={m['median_max_t_all']:.4f}"
            )

    W.log(f"\n=== TIMS BENCH SLIP ev-054ce0e8ddfa13d8 ===\n  {json.dumps(slip_detail, indent=2)}")
    W.log(
        f"\n=== ARM B UNIQUE MEASURED RELATIVES ===\n"
        f"  base top-8 T>=0.35: {len(arm_b_rel_rows_base_t35):,}\n"
        f"  base top-8 T>=0.45: {len(arm_b_rel_rows_base_t45):,} "
        f"(pos-query needed: {len(arm_b_rel_rows_base_t45_pos):,}, neg-query needed: {len(arm_b_rel_rows_base_t45_neg):,})\n"
        f"  ext  top-8 T>=0.45: {len(arm_b_rel_rows_ext_t45):,}\n"
        f"  hide_noref keys overlapping new extlib: {n_hide_keys_in_ext}, coconut: {n_hide_keys_in_coco}"
    )

    man_dict = man.to_json()
    out = {
        "schema": "w18_c2a_coverage_audit/v1",
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "external_check_read": 0,
        "locked_paths_opened": int(man_dict.get("n_locked_paths_opened", 0)),
        "pool_sizes": {
            "base_combined_allowed": int(allow_base.sum()),
            "arm_a1_extlib_allowed": int(allow_ext.sum()),
            "arm_a1_new_structs": int(pools["n_new_ext_structs"]),
            "arm_a1_extra_usable_spectra": int(pools["n_extra_usable_spectra"]),
            "arm_a1_existing_keys_augmented": int(pools["n_existing_keys_augmented"]),
            "coconut_g2_allowed": int(coco.allowed.sum()),
            "coconut_g2_total_rows": 839012,
        },
        "hide_overlap_excluded": {
            "mols_with_hide_key_in_new_extlib": int(n_hide_keys_in_ext),
            "mols_with_hide_key_in_coconut": int(n_hide_keys_in_coco),
        },
        "arm_b_unique_relatives": {
            "base_top8_t35": len(arm_b_rel_rows_base_t35),
            "base_top8_t45": len(arm_b_rel_rows_base_t45),
            "base_top8_t45_pos_queries": len(arm_b_rel_rows_base_t45_pos),
            "base_top8_t45_neg_queries": len(arm_b_rel_rows_base_t45_neg),
            "ext_top8_t45": len(arm_b_rel_rows_ext_t45),
        },
        "all_shortlist_coverage": results_all,
        "answer_only_coverage": results_ans,
        "tims_slip_ev_054ce0e8ddfa13d8": slip_detail,
        "total_seconds": round(time.time() - t0, 1),
    }
    out_path = OUT_DIR / "coverage_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    W.log(f"DONE coverage audit in {out['total_seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
