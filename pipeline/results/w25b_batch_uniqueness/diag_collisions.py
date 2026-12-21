#!/usr/bin/env python3
"""Wave 25B Phase-0 Diagnostic (`0.0 CU`, local Python):
Batch-Level Duplicate-Structure Conflict Resolution on `boardsim_ac dev_2_3` (`20 x 400`).

Captures full per-candidate Top-25 features (`keys`, `score`, `eff_score`, `lib_sim`, `lib_cut`,
`promoted`, `sp_plus_f`, `prior`, `is_generated`, `source`) for exact shipped baselines:
  - `base_0501` (`0.50289`)
  - `base_0501_w22b` (`0.50706`)
  - `w22b_w20c_k1` (`0.51194`)
  - `w22b_w20c_cal_r1` (`0.51350`)

Verifies `0.000e+00` bit-exact parity against published W22B/W20C/W23B numbers, then measures:
  1. Ground-truth `inchikey14` distinctness within each 400-molecule board.
  2. Exact Rank-1 and Rank-1-vs-Top-K duplicate `inchikey14` collision statistics.
  3. Truth distribution & Rank-2..25 rescue potential inside colliding groups.
  4. Theoretical Oracle Headroom (Oracle 1..3) in `m7_probes`, unweighted MRR, per-stratum,
     `Enveda`, and `TIMS Bench`, plus diagnostic signal separation (`lib_sim`, `margin`, `eff_margin`).

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1.txt` reads.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import datetime
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import library_match
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS, OUT
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.results.w19a_mass_vnp import placement_utils as PU
from pipeline.results.w20c_mass_vnp_v2 import eval_w20c_cal_r1_oof as CAL_R1
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w25b_batch_uniqueness"
W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W23B_CACHE_DIR = Path("/home/dean/mass-spec-w23b-mass-vnp-v3-reach/build/w23b_mass_vnp_v3_reach")

LIB_GATE = 0.80
TAU_LOCK = 0.95
R1_LIB_GATE = 0.60
TAU1 = 9.0
PS1_MIN = 0.0
GUARD_NAME = "a4b_dem_b2_s25_t95"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _compute_eff_scores(
    tot_m: np.ndarray,
    lib_m: np.ndarray,
    cut_m: np.ndarray,
    guard_name: str | None,
) -> np.ndarray:
    """Compute exact effective ordering score matching `order_with_promotion_guard`."""
    tot_clean = np.nan_to_num(tot_m, nan=-1e9)
    if guard_name is None:
        return tot_clean.copy()
    spec = library_match.PROMO_GUARD_SPECS[guard_name]
    b0 = float(spec["base_bonus"])
    b1 = float(spec["slope"])
    tau_lock = float(spec["lock_cutoff"])
    raw_prom = np.isfinite(lib_m) & (lib_m >= cut_m)
    hard_mask = raw_prom & (lib_m >= tau_lock)
    soft_mask = raw_prom & (~hard_mask)
    bonus = np.where(soft_mask, b0 + b1 * np.maximum(0.0, np.nan_to_num(lib_m, nan=0.0) - cut_m), 0.0)
    eff = np.where(soft_mask, tot_clean + bonus, tot_clean)
    return eff


def capture_or_load_full_cache() -> dict[str, Any]:
    """Capture or load full per-candidate Top-25 features on `boardsim_ac dev_2_3` (`20 x 400`)
    for `base_0501`, `base_0501_w22b`, `w22b_w20c_k1`, and `w22b_w20c_cal_r1`."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = WORK_DIR / "boardsim_w22b_w20c_full_cache.json"
    if cache_path.is_file():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("schema_version") == "w25b_boardsim_full_cache/v1":
            log(f"Loaded cached full per-candidate boardsim data: {cache_path}")
            return data

    t0 = time.time()
    m7_data = json.loads(PU.M7_PROBES_JSON.read_text(encoding="utf-8"))
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    BAD.assert_no_casmi(manifest_bs["dataset"].astype(str).unique().tolist())

    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )
    log("Building exact 0.501 (`lse_fiora_v2`) spectral LUTs...")
    luts = PU._build_luts_0501_and_w18e()

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)
    sl_full = luts["sl_full"]
    prim_pairs = set(bctx.mol_cands.keys())
    sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)
    lut_fiora: dict[tuple[str, str], dict[str, float]] = {}
    for (ds, mid), grp in sl_prim.assign(v=luts["sp_fiora_base"][sl_prim_idx]).groupby(["dataset", "molecule_id"], sort=False):
        lut_fiora[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))

    orig_prep = BAC._prepare_molecule_stage1_stage2
    orig_bdn = BDN.apply_batch_delta_network
    orig_order = rank_score.order
    base_prep_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

    def _prep_0501(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = base_prep_cache.get(k)
        if hit is not None:
            return hit
        df0, excl = orig_prep(
            c_ctx, ds, mid, stratum, spec_now13,
            tau_cluster=kw.get("tau_cluster"),
            same_murcko_dmw_da=kw.get("same_murcko_dmw_da"),
        )
        mb = lut_fiora.get((str(ds), str(mid)))
        if not df0.empty and mb:
            sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) > 0:
                ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
                sp_b = df0["sp_all"].to_numpy(dtype=np.float64).copy()
                tot_b = df0["tot_base"].to_numpy(dtype=np.float64).copy()
                for j, kk in enumerate(ks_l):
                    if kk in mb:
                        v = mb[kk]
                        idx = sl_idx[j]
                        tot_b[idx] += v - sp_b[idx]
                        sp_b[idx] = v
                df0 = df0.copy()
                df0["sp_all"] = sp_b
                df0["tot_base"] = tot_b
                df0["sp_plus_f"] = sp_b + df0["formula"].to_numpy(dtype=np.float64)
        base_prep_cache[k] = (df0, excl)
        return df0, excl

    fold_map = {
        (str(d), str(m)): str(f)
        for d, m, f in zip(manifest_bs["dataset"], manifest_bs["molecule_id"], manifest_bs["fold"])
    }

    t_b0 = time.time()
    board_data_cache: list[dict[str, Any]] = []
    for b_idx, bdf in enumerate(boards):
        n_mol_b = len(bdf)
        mol_pairs = [(str(d), str(m)) for d, m in zip(bdf["dataset"], bdf["molecule_id"])]
        strata_arr = bdf["stratum"].astype(str).tolist()
        dfs, excls, lib_list, cut_list = [], [], [], []
        for (ds, mid), stratum in zip(mol_pairs, strata_arr):
            df_m, excl = _prep_0501(bctx, ds, mid, stratum, spec_now13)
            dfs.append(df_m)
            excls.append(excl)
            is_twins = stratum == "Class1_twins"
            is_light = bctx.mol_info[(ds, mid)]["is_light_le348"]
            lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec_now13, is_twins=is_twins, is_light_le348=is_light)
            lib_list.append(lib_m)
            cut_list.append(cut_m)

        lens = [len(d) for d in dfs]
        offsets = np.cumsum([0] + lens)
        mol_arr = np.repeat(np.arange(n_mol_b, dtype=np.int64), lens)
        tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
        frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
        keys_arr = np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)])
        smiles_arr = np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)])
        fkeys_arr = np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)])
        lib_arr = np.concatenate([x for x in lib_list if len(x)])
        cut_arr = np.concatenate([x for x in cut_list if len(x)])

        board_id = int(bdf["board_id"].iat[0]) if "board_id" in bdf.columns else b_idx
        tot_post, _ = orig_bdn(
            mol_arr=mol_arr, n_mol=n_mol_b, mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
            tot=tot_arr, frank=frank_arr, keys=keys_arr, smiles=smiles_arr,
            formula_key=fkeys_arr, spectra=[bctx.spectra_by_mol.get(mp, []) for mp in mol_pairs],
            lib_sim=lib_arr, lib_cut=cut_arr, batch_ids=None,
            config=BDN.RECOMMENDED_CONFIG,
        )
        board_data_cache.append({
            "board_id": board_id,
            "mol_pairs": mol_pairs,
            "strata_arr": strata_arr,
            "dfs": dfs,
            "excls": excls,
            "offsets": offsets,
            "tot_post": tot_post,
            "frank_arr": frank_arr,
            "lib_arr": lib_arr,
            "cut_arr": cut_arr,
        })
    log(f"Pre-computed post-BDN arrays for {len(boards)} boards in {time.time() - t_b0:.1f}s")

    spec_v1 = bctx.get_specialist(spec_now13.deep_reach_specialist_dir)
    spec_sh = bctx.get_specialist(spec_now13.deep_reach_shift_specialist_dir)
    policy = spec_now13.build_admission_policy()

    obs_meta: list[dict[str, Any]] = []
    arms_captured: dict[str, list[dict[str, Any]]] = {}

    for arm_name, guard_name in (("base_0501", None), ("base_0501_w22b", GUARD_NAME)):
        t_a = time.time()
        rows_out: list[dict[str, Any]] = []
        for bd_b in board_data_cache:
            board_id = bd_b["board_id"]
            mol_pairs = bd_b["mol_pairs"]
            strata_arr = bd_b["strata_arr"]
            dfs = bd_b["dfs"]
            excls = bd_b["excls"]
            offsets = bd_b["offsets"]
            tot_arr = bd_b["tot_post"]
            frank_arr = bd_b["frank_arr"]
            lib_arr = bd_b["lib_arr"]
            cut_arr = bd_b["cut_arr"]

            for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
                st, en = int(offsets[i]), int(offsets[i + 1])
                df_m = dfs[i]
                info = bctx.mol_info[(ds, mid)]
                tkeys = sorted(info["truth_keys"])
                tkeys_set = set(tkeys)
                cid = str(info.get("cluster_id", f"{ds}:{mid}"))

                if arm_name == "base_0501":
                    obs_meta.append({
                        "board_id": board_id,
                        "pos": i,
                        "dataset": ds,
                        "molecule_id": mid,
                        "mol_key": f"{ds}:{mid}",
                        "stratum": stratum,
                        "fold": fold_map[(ds, mid)],
                        "cluster_id": cid,
                        "truth_keys": tkeys,
                        "is_light_le348": bool(info.get("is_light_le348", False)),
                    })

                if en <= st:
                    rows_out.append({
                        "keys": [], "scores": [], "eff_scores": [], "lib_sim": [], "lib_cut": [],
                        "promoted": [], "sp_plus_f": [], "prior": [], "is_generated": [],
                        "shortlist_keys": [], "lib_max": 0.0, "is_promoted": False, "base_mrr": 0.0,
                    })
                    continue

                tot_m = tot_arr[st:en]
                frank_m = frank_arr[st:en]
                lib_m = lib_arr[st:en]
                cut_m = cut_arr[st:en]
                eff_m = _compute_eff_scores(tot_m, lib_m, cut_m, guard_name)
                lib_max = float(np.nanmax(lib_m)) if np.isfinite(lib_m).any() else 0.0
                mol0 = np.zeros(en - st, dtype=np.int64)

                if guard_name is None:
                    perm, prom = orig_order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
                else:
                    perm, prom = library_match.order_with_promotion_guard(
                        mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m,
                        library_promotion_guard=guard_name,
                    )
                is_promoted = bool(prom.any())
                top_perm = perm[:BAC.CUT]

                sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
                f_m = df_m["formula"].to_numpy(dtype=np.float64)
                fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
                prior_m = df_m["prior"].to_numpy(dtype=np.float64)
                known_rows = []
                fk_to_f = {}
                key_to_feat: dict[str, dict[str, Any]] = {}
                for rnk, idx in enumerate(top_perm, start=1):
                    ii = int(idx)
                    fki = int(fk_m[ii])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                    kk = str(df_m["key"].iat[ii])
                    ls = float(lib_m[ii]) if math.isfinite(float(lib_m[ii])) else 0.0
                    lc = float(cut_m[ii]) if math.isfinite(float(cut_m[ii])) else 0.75
                    sc = float(tot_m[ii]) if math.isfinite(float(tot_m[ii])) else -1e9
                    es = float(eff_m[ii]) if math.isfinite(float(eff_m[ii])) else -1e9
                    spf = float(sp_f_m[ii]) if math.isfinite(float(sp_f_m[ii])) else 0.0
                    pr_v = float(prior_m[ii]) if math.isfinite(float(prior_m[ii])) else 0.0
                    key_to_feat[kk] = {
                        "score": sc, "eff_score": es, "lib_sim": ls, "lib_cut": lc,
                        "promoted": bool(prom[ii]), "sp_plus_f": spf, "prior": pr_v, "is_generated": False,
                    }
                    known_rows.append({
                        "molecule_id": mid, "key": kk, "rank": rnk,
                        "score": sc, "sp_plus_f": spf, "prior": pr_v,
                        "formula_key": fki, "formula_rank": int(frank_m[ii]),
                        "promoted": bool(prom[ii]), "is_generated": False, "source": "index",
                    })
                default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
                k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
                k_f2_vals = [float(df_m["flare_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))]
                k_g2_vals = [float(df_m["glacier_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))]
                known_ctx = {
                    "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                    "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                    "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                    "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                    **LIR.known_rank_context(k_sp_vals),
                }
                mode_tag = "twins" if stratum == "Class1_twins" else "noref"
                is_c3 = stratum in BAC.CLASS3_STRATA
                cond_tag = "B" if is_c3 else "A"
                excl = excls[i]
                parent_excl = set(excl) | bctx.e180_keys
                del_ranks: set[int] = set()
                surv_smis: list[str] = []
                if stratum == "Class3B_cluster":
                    orig_df = bctx.mol_cands[(ds, mid)]
                    orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys_set)]
                    if not orig_b.empty:
                        o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                        o_keys = orig_b["key"].astype(str).to_numpy()[o_idx]
                        for rnk_1, ok in enumerate(o_keys[:15], start=1):
                            if ok in excl:
                                del_ranks.add(rnk_1)
                    surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]
                raw_novs = bctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
                if raw_novs:
                    if stratum == "Class3B_cluster":
                        filt_novs = BAD.filter_generated_by_parent_exclusion(
                            raw_novs, parent_excl, strict_tier3b=True, deleted_seed_ranks=del_ranks,
                            surviving_top_seed_smiles=surv_smis, fp_cache=bctx._fp_cache,
                        )
                    else:
                        filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl)
                else:
                    filt_novs = []
                novels = []
                for g in filt_novs:
                    f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    gc = dict(g)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                    novels.append(gc)
                if novels:
                    X1 = LIR.extract_pool_features(novels, known_ctx, schema=spec_v1.feature_schema)
                    pr = spec_v1.predict_proba(X1)
                    if spec_sh is not None:
                        Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
                        w_sh = float(spec_now13.deep_reach_shift_blend_weight)
                        pr = (1.0 - w_sh) * pr + w_sh * spec_sh.predict_proba(Xsh)
                    merged = LIR.admit_specialist_candidates(known_rows, novels, pr, policy, top_k=BAC.CUT)
                else:
                    merged = list(known_rows)

                keys_o, sc_o, es_o, ls_o, lc_o, prm_o, spf_o, pri_o, gen_o = [], [], [], [], [], [], [], [], []
                for r in merged:
                    kk = str(r["key"])
                    keys_o.append(kk)
                    if kk in key_to_feat and not bool(r.get("is_generated", False)):
                        ft = key_to_feat[kk]
                        sc_o.append(round(ft["score"], 5))
                        es_o.append(round(ft["eff_score"], 5))
                        ls_o.append(round(ft["lib_sim"], 5))
                        lc_o.append(round(ft["lib_cut"], 5))
                        prm_o.append(bool(ft["promoted"]))
                        spf_o.append(round(ft["sp_plus_f"], 5))
                        pri_o.append(round(ft["prior"], 5))
                        gen_o.append(False)
                    else:
                        scv = float(r.get("score", 0.0)) if math.isfinite(float(r.get("score", 0.0))) else 0.0
                        spfv = float(r.get("sp_plus_f", 0.0)) if math.isfinite(float(r.get("sp_plus_f", 0.0))) else 0.0
                        sc_o.append(round(scv, 5))
                        es_o.append(round(scv, 5))
                        ls_o.append(0.0)
                        lc_o.append(0.75)
                        prm_o.append(False)
                        spf_o.append(round(spfv, 5))
                        pri_o.append(0.0)
                        gen_o.append(True)

                mv = PU.mrr_at_k(keys_o, tkeys_set, k=BAC.CUT)
                sl_keys = sorted(set(df_m.loc[df_m["in_shortlist"].to_numpy(dtype=bool), "key"].astype(str).tolist()))
                rows_out.append({
                    "keys": keys_o,
                    "scores": sc_o,
                    "eff_scores": es_o,
                    "lib_sim": ls_o,
                    "lib_cut": lc_o,
                    "promoted": prm_o,
                    "sp_plus_f": spf_o,
                    "prior": pri_o,
                    "is_generated": gen_o,
                    "shortlist_keys": sl_keys,
                    "lib_max": round(lib_max, 6),
                    "is_promoted": is_promoted,
                    "base_mrr": round(mv, 8),
                })

        arms_captured[arm_name] = rows_out
        log(f"Captured {arm_name} ({len(rows_out)} obs) in {time.time() - t_a:.1f}s")

    # Verify bit-exact parity vs W23B cache!
    ref_bs = json.loads((W23B_CACHE_DIR / "boardsim_0501_w22b_cache.json").read_text(encoding="utf-8"))
    for an in ("base_0501", "base_0501_w22b"):
        m_new = np.array([r["base_mrr"] for r in arms_captured[an]], dtype=np.float64)
        m_ref = np.array([r["base_mrr"] for r in ref_bs["arms"][an]], dtype=np.float64)
        diff = float(np.max(np.abs(m_new - m_ref)))
        assert diff == 0.0, f"PARITY FAILURE {an}: max_abs_diff={diff}"
        for rn, rr in zip(arms_captured[an], ref_bs["arms"][an]):
            assert rn["keys"] == rr["top25_keys"], f"keys mismatch on {an}"
        log(f"[PARITY PASS] {an}: max_abs_diff={diff:.1e}, 8000/8000 top25_keys IDENTICAL!")

    # Now build exact w22b + w20c KEEP1 and cal_r1 arms!
    log("Building exact w22b + w20c (`k1` and `cal_r1`) per-candidate arrays...")
    queries_df = pd.read_parquet(W20C_CACHE_DIR / "queries_dev23.parquet")
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())
    top25_5b = pd.read_parquet(W20C_CACHE_DIR / "top25_5b_dev23.parquet")
    w20c_neural_raw = pd.read_parquet(W20C_CACHE_DIR / "top25_neural_scores_dev23.parquet")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["cv2_cfg"]
    w20c_neural = W20C_E._attach_db_aligned_score(w20c_neural_raw, anchors, cv2_cfg)
    w5b_sinfo = W20C_E._build_system_luts("w20c_5b", top25_5b, w20c_neural, queries_df, W20C_E.W20C_5B_FEAT_COLS, uniq_folds)
    out_luts_5b = w5b_sinfo["regime_blind_oof"]["out_luts"]

    w22b_rows = arms_captured["base_0501_w22b"]
    for mode_tag, mode in (("w22b_w20c_k1", "k1"), ("w22b_w20c_cal_r1", "cal_r1")):
        out_rows = []
        for idx, (om, ar) in enumerate(zip(obs_meta, w22b_rows)):
            ts = frozenset(om["truth_keys"])
            st_name = str(om["stratum"])
            lm = float(ar["lib_max"])
            base_keys = list(ar["keys"])
            db_vec = [float(key_to_cv2.get((str(om["dataset"]), str(om["molecule_id"])), {}).get(k, float("nan"))) for k in base_keys[:25]]
            f = str(om["fold"])
            vcond = PU.STRATUM_TO_VIRT_COND[st_name]
            vc = out_luts_5b[f].get((vcond, str(om["dataset"]), str(om["molecule_id"])), ())

            if lm >= LIB_GATE or not vc or not base_keys:
                fk = base_keys
            elif mode == "k1":
                fk, _ = W20C_E.place_tiered_keep1_bounded(
                    base_keys, db_vec, vc, lib_max=lm, lib_gate=LIB_GATE,
                    db_shortlist_keys=frozenset(ar["shortlist_keys"]),
                    k2=2, tau2=3.0, k3=1, tau3=3.0, k_tail=0,
                )
            else:
                fk, _ = CAL_R1.place_cal_r1_with_lib_gate(
                    base_keys, db_vec, vc, lib_max=lm, lib_gate=LIB_GATE, r1_lib_gate=R1_LIB_GATE,
                    db_shortlist_keys=frozenset(ar["shortlist_keys"]),
                    tau1=TAU1, ps1_min=PS1_MIN, k2=2, tau2=3.0, k3=1, tau3=3.0,
                )

            # Map original DB candidate features + virtual candidate features onto fk
            db_feat_by_k = {
                ar["keys"][j]: (
                    ar["scores"][j], ar["eff_scores"][j], ar["lib_sim"][j], ar["lib_cut"][j],
                    ar["promoted"][j], ar["sp_plus_f"][j], ar["prior"][j], ar["is_generated"][j],
                )
                for j in range(len(ar["keys"]))
            }
            vc_by_k = {str(c["comp_key"]): c for c in vc}

            sc_o, es_o, ls_o, lc_o, prm_o, spf_o, pri_o, gen_o = [], [], [], [], [], [], [], []
            # If a virtual candidate is inserted, estimate its score on the `eff_scores` scale
            # cleanly using the surrounding DB candidate's neural-margin offset!
            r1_db_sc = float(ar["scores"][0]) if ar["scores"] else 0.0
            r1_db_n = db_vec[0] if db_vec and math.isfinite(db_vec[0]) else 0.0
            for kk in fk:
                if kk in db_feat_by_k:
                    scv, esv, lsv, lcv, prmv, spfv, priv, genv = db_feat_by_k[kk]
                    sc_o.append(scv); es_o.append(esv); ls_o.append(lsv); lc_o.append(lcv)
                    prm_o.append(prmv); spf_o.append(spfv); pri_o.append(priv); gen_o.append(genv)
                else:
                    vinfo = vc_by_k.get(kk, {})
                    vn = float(vinfo.get("s_neural_virt", float("nan")))
                    # Approximate DB-scale score: r1_db_sc + (vn - r1_db_n) if finite else r1_db_sc
                    approx_sc = r1_db_sc + (vn - r1_db_n) if math.isfinite(vn) else r1_db_sc
                    sc_o.append(round(approx_sc, 5))
                    es_o.append(round(approx_sc, 5))
                    ls_o.append(0.0)
                    lc_o.append(0.75)
                    prm_o.append(False)
                    spf_o.append(round(vn, 5) if math.isfinite(vn) else 0.0)
                    pri_o.append(0.0)
                    gen_o.append(True)

            mv = PU.mrr_at_k(fk, ts, k=25)
            out_rows.append({
                "keys": fk,
                "scores": sc_o,
                "eff_scores": es_o,
                "lib_sim": ls_o,
                "lib_cut": lc_o,
                "promoted": prm_o,
                "sp_plus_f": spf_o,
                "prior": pri_o,
                "is_generated": gen_o,
                "lib_max": ar["lib_max"],
                "is_promoted": ar["is_promoted"],
                "base_mrr": round(mv, 8),
            })
        arms_captured[mode_tag] = out_rows

    # Drop shortlist_keys before saving cache to keep it lean
    for an in ("base_0501", "base_0501_w22b"):
        for r in arms_captured[an]:
            r.pop("shortlist_keys", None)

    # Verify exact m7_probes parity against published W23B Upgrade 0!
    strata_arr = np.asarray([str(o["stratum"]) for o in obs_meta], dtype=object)
    m7_w = m7_data["weights"]
    expected = {
        "base_0501": 0.50289,
        "base_0501_w22b": 0.50706,
        "w22b_w20c_k1": 0.51194,
        "w22b_w20c_cal_r1": 0.51350,
    }
    for an, exp_v in expected.items():
        mrr_arr = np.array([r["base_mrr"] for r in arms_captured[an]], dtype=np.float64)
        got = sum(float(m7_w[st]) * float(mrr_arr[strata_arr == st].mean()) for st in BAC.STRATA)
        assert abs(got - exp_v) < 2e-5, f"PARITY FAILURE {an}: got {got:.6f}, expected {exp_v:.5f}"
        log(f"[PARITY PASS] {an}: m7_probes = {got:.6f} (expected {exp_v:.5f})")

    payload = {
        "schema_version": "w25b_boardsim_full_cache/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_boards": 20,
        "board_size": 400,
        "n_obs": len(obs_meta),
        "m7_weights": m7_w,
        "obs": obs_meta,
        "arms": arms_captured,
    }
    cache_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    log(f"Wrote {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")
    return payload


def m7_weighted_score(mrr: np.ndarray, obs: Sequence[Mapping[str, Any]], m7_w: Mapping[str, float]) -> float:
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    return sum(float(m7_w[st]) * float(mrr[strata == st].mean()) for st in BAC.STRATA)


def dataset_m7_delta(
    mrr_cand: np.ndarray,
    mrr_base: np.ndarray,
    obs: Sequence[Mapping[str, Any]],
    m7_w: Mapping[str, float],
    dataset_name: str,
) -> float:
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    st_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    total_w = 0.0
    total_d = 0.0
    for st in BAC.STRATA:
        mask = (ds_arr == dataset_name) & (st_arr == st)
        if mask.any():
            w = float(m7_w[st])
            total_w += w
            total_d += w * float((mrr_cand[mask] - mrr_base[mask]).mean())
    return total_d / total_w if total_w > 0.0 else 0.0


def demote_key(keys: Sequence[str], target_key: str) -> list[str]:
    """Move `target_key` to the end of the Top-25 list (preserving order of all other keys)."""
    out = [k for k in keys if k != target_key]
    if len(out) < len(keys):
        out.append(target_key)
    return out


def demote_keys_set(keys: Sequence[str], bad_keys: set[str]) -> list[str]:
    kept = [k for k in keys if k not in bad_keys]
    moved = [k for k in keys if k in bad_keys]
    return kept + moved


def analyze_arm(
    arm_name: str,
    obs: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    m7_w: Mapping[str, float],
) -> dict[str, Any]:
    n_obs = len(obs)
    by_board: dict[int, list[int]] = defaultdict(list)
    for idx, om in enumerate(obs):
        by_board[int(om["board_id"])].append(idx)

    base_mrr = np.array([float(r["base_mrr"]) for r in rows], dtype=np.float64)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    base_m7 = m7_weighted_score(base_mrr, obs, m7_w)
    base_unw = float(base_mrr.mean())

    # 1. Ground-truth distinctness per board
    gt_dup_keys_per_board = []
    gt_dup_pairs_per_board = []
    gt_same_mol_per_board = []
    for bid, idxs in sorted(by_board.items()):
        mkeys = [obs[i]["mol_key"] for i in idxs]
        gt_same_mol_per_board.append(len(mkeys) - len(set(mkeys)))
        tk_to_idxs: dict[str, list[int]] = defaultdict(list)
        for i in idxs:
            for tk in obs[i]["truth_keys"]:
                tk_to_idxs[tk].append(i)
        dups = {k: v for k, v in tk_to_idxs.items() if len(v) > 1}
        gt_dup_keys_per_board.append(len(dups))
        gt_dup_pairs_per_board.append(sum(len(v) - 1 for v in dups.values()))

    # 2. Rank-1 collision statistics & Oracle headroom
    r1_dup_keys_per_board = []
    r1_involved_per_board = []
    r1_excess_per_board = []
    r1_vs_top5_hits_per_board = []
    r1_vs_top25_hits_per_board = []

    group_truth_counts = {0: 0, 1: 0, 2: 0}  # 2 means >= 2
    loser_truth_rank_hist: dict[str, int] = defaultdict(int)  # "rank1_true", "rank2", "rank3", "rank4_5", "rank6_25", "absent"
    stratum_collision_counts: dict[str, int] = defaultdict(int)
    stratum_loser_r2_counts: dict[str, int] = defaultdict(int)

    # Detailed signal comparison: owner (truth==X) vs false collider (truth!=X) when group has exactly 1 true owner
    owner_sigs: list[dict[str, float]] = []
    collider_sigs: list[dict[str, float]] = []
    pair_owner_wins = defaultdict(int)
    pair_total = 0

    oracle1_mrr = base_mrr.copy()  # best single owner per R1 collision
    oracle2_mrr = base_mrr.copy()  # best subset of demotions among R1 collisions
    oracle3_mrr = base_mrr.copy()  # demote X from ANY rank 1..25 in Query B when Query A has X at R1 (oracle)
    naive_lib_mrr = base_mrr.copy()  # simple blind rule: keep highest (promoted, lib_sim, eff_score) owner; demote others if lib_B < 0.85
    naive_eff_mrr = base_mrr.copy()  # simple blind rule: keep highest (promoted, eff_margin) owner; demote others if lib_B < 0.85

    sample_cases: list[dict[str, Any]] = []

    for bid, idxs in sorted(by_board.items()):
        r1_map: dict[str, list[int]] = defaultdict(list)
        for i in idxs:
            ks = rows[i]["keys"]
            if ks:
                r1_map[ks[0]].append(i)

        dup_r1 = {k: v for k, v in r1_map.items() if len(v) > 1}
        r1_dup_keys_per_board.append(len(dup_r1))
        r1_involved_per_board.append(sum(len(v) for v in dup_r1.values()))
        r1_excess_per_board.append(sum(len(v) - 1 for v in dup_r1.values()))

        # R1 vs Top-K across board
        all_r1_keys = set(r1_map.keys())
        c_top5 = 0
        c_top25 = 0
        for i in idxs:
            ks = rows[i]["keys"]
            ts = frozenset(obs[i]["truth_keys"])
            bad_for_i_oracle3 = set()
            for r_pos, k in enumerate(ks):
                if k in r1_map:
                    others = [j for j in r1_map[k] if j != i]
                    if others:
                        if 1 <= r_pos < 5:
                            c_top5 += 1
                        if 1 <= r_pos < 25:
                            c_top25 += 1
                        # Oracle 3: demote k from i if k is not truth of i and some other query has k at R1
                        if k not in ts:
                            bad_for_i_oracle3.add(k)
            if bad_for_i_oracle3:
                new_ks = demote_keys_set(ks, bad_for_i_oracle3)
                new_m = PU.mrr_at_k(new_ks, ts, k=25)
                if new_m > oracle3_mrr[i]:
                    oracle3_mrr[i] = new_m
        r1_vs_top5_hits_per_board.append(c_top5)
        r1_vs_top25_hits_per_board.append(c_top25)

        for key_x, grp in dup_r1.items():
            t_flags = [key_x in obs[i]["truth_keys"] for i in grp]
            n_true = sum(t_flags)
            group_truth_counts[min(n_true, 2)] += 1

            # Oracle 2: demote key_x in every member of grp if doing so increases MRR
            dem_mrrs = {}
            for i in grp:
                stratum_collision_counts[str(obs[i]["stratum"])] += 1
                ts = frozenset(obs[i]["truth_keys"])
                dm = PU.mrr_at_k(demote_key(rows[i]["keys"], key_x), ts, k=25)
                dem_mrrs[i] = dm
                if dm > base_mrr[i]:
                    oracle2_mrr[i] = dm

                # Track rank of truth for non-truth members
                if key_x in ts:
                    loser_truth_rank_hist["rank1_true"] += 1
                else:
                    ks = rows[i]["keys"]
                    t_ranks = [pos + 1 for pos, k in enumerate(ks) if k in ts]
                    if not t_ranks:
                        loser_truth_rank_hist["absent"] += 1
                    else:
                        tr = min(t_ranks)
                        if tr == 2:
                            loser_truth_rank_hist["rank2"] += 1
                            stratum_loser_r2_counts[str(obs[i]["stratum"])] += 1
                        elif tr == 3:
                            loser_truth_rank_hist["rank3"] += 1
                        elif tr <= 5:
                            loser_truth_rank_hist["rank4_5"] += 1
                        else:
                            loser_truth_rank_hist["rank6_25"] += 1

            # Oracle 1: choose the single best owner i* in grp to keep X, demote X in all j != i*
            # Maximize sum_{j != i*} (dem_mrrs[j] - base_mrr[j])  (weighted by m7 weight or unweighted; try m7-weighted!)
            best_owner = None
            best_gain = -1e9
            for cand_owner in grp:
                g_val = 0.0
                for j in grp:
                    if j != cand_owner:
                        g_val += float(m7_w[str(obs[j]["stratum"])]) * (dem_mrrs[j] - base_mrr[j])
                if g_val > best_gain:
                    best_gain = g_val
                    best_owner = cand_owner
            if best_gain > 0.0 and best_owner is not None:
                for j in grp:
                    if j != best_owner:
                        oracle1_mrr[j] = dem_mrrs[j]

            # Helper to extract per-query confidence features at R1
            def _q_feats(i: int) -> dict[str, float]:
                r = rows[i]
                ls0 = float(r["lib_sim"][0]) if r["lib_sim"] else 0.0
                es0 = float(r["eff_scores"][0]) if r["eff_scores"] else 0.0
                es1 = float(r["eff_scores"][1]) if len(r["eff_scores"]) > 1 else (es0 - 10.0)
                sc0 = float(r["scores"][0]) if r["scores"] else 0.0
                sc1 = float(r["scores"][1]) if len(r["scores"]) > 1 else (sc0 - 10.0)
                sp0 = float(r["sp_plus_f"][0]) if r["sp_plus_f"] else 0.0
                sp1 = float(r["sp_plus_f"][1]) if len(r["sp_plus_f"]) > 1 else (sp0 - 10.0)
                pr0 = float(r["prior"][0]) if r["prior"] else 0.0
                return {
                    "lib_r1": ls0,
                    "lib_max": float(r["lib_max"]),
                    "promoted_r1": 1.0 if (r["promoted"] and r["promoted"][0]) else 0.0,
                    "eff_score_r1": es0,
                    "eff_margin": es0 - es1,
                    "raw_score_r1": sc0,
                    "raw_margin": sc0 - sc1,
                    "sp_r1": sp0,
                    "sp_margin": sp0 - sp1,
                    "prior_r1": pr0,
                    "is_gen_r1": 1.0 if (r["is_generated"] and r["is_generated"][0]) else 0.0,
                }

            fmap = {i: _q_feats(i) for i in grp}

            # Naive blind check 1: highest (promoted_r1, lib_r1, eff_margin)
            owner_lib = max(grp, key=lambda i: (fmap[i]["promoted_r1"], fmap[i]["lib_r1"], fmap[i]["eff_margin"]))
            for j in grp:
                if j != owner_lib and fmap[j]["lib_r1"] < 0.85:
                    naive_lib_mrr[j] = dem_mrrs[j]

            # Naive blind check 2: highest (promoted_r1, eff_margin)
            owner_eff = max(grp, key=lambda i: (fmap[i]["promoted_r1"], fmap[i]["eff_margin"]))
            for j in grp:
                if j != owner_eff and fmap[j]["lib_r1"] < 0.85:
                    naive_eff_mrr[j] = dem_mrrs[j]

            # Signal separation when exactly 1 true owner exists
            if n_true == 1:
                own_i = [i for i, tf in zip(grp, t_flags) if tf][0]
                f_own = fmap[own_i]
                owner_sigs.append(f_own)
                for j, tf in zip(grp, t_flags):
                    if not tf:
                        f_col = fmap[j]
                        collider_sigs.append(f_col)
                        pair_total += 1
                        for ksig in ("lib_r1", "eff_margin", "raw_margin", "eff_score_r1", "raw_score_r1", "sp_r1", "sp_margin", "promoted_r1"):
                            if f_own[ksig] > f_col[ksig] + 1e-9:
                                pair_owner_wins[ksig] += 1
                            elif abs(f_own[ksig] - f_col[ksig]) <= 1e-9:
                                pair_owner_wins[ksig + "_tie"] += 1

            if len(sample_cases) < 15 and bid == 0:
                sample_cases.append({
                    "board_id": bid,
                    "key_x": key_x,
                    "n_true": n_true,
                    "members": [
                        {
                            "mol_key": obs[i]["mol_key"],
                            "stratum": obs[i]["stratum"],
                            "is_truth_x": key_x in obs[i]["truth_keys"],
                            "base_mrr": round(float(base_mrr[i]), 4),
                            "dem_mrr": round(float(dem_mrrs[i]), 4),
                            "lib_r1": round(fmap[i]["lib_r1"], 4),
                            "prom_r1": bool(fmap[i]["promoted_r1"]),
                            "eff_margin": round(fmap[i]["eff_margin"], 3),
                            "raw_margin": round(fmap[i]["raw_margin"], 3),
                            "sp_margin": round(fmap[i]["sp_margin"], 3),
                        }
                        for i in grp
                    ],
                })

    def _summarize_vec(vec: np.ndarray) -> dict[str, Any]:
        m7 = m7_weighted_score(vec, obs, m7_w)
        by_st = {st: round(float((vec[strata == st] - base_mrr[strata == st]).mean()), 5) for st in BAC.STRATA}
        n_wins = int((vec > base_mrr + 1e-12).sum())
        n_losses = int((vec < base_mrr - 1e-12).sum())
        h1_cnt = int(((base_mrr >= 0.9999) & (vec < 0.9999)).sum())
        return {
            "m7": round(m7, 5),
            "delta_m7": round(m7 - base_m7, 5),
            "delta_unweighted": round(float(vec.mean() - base_unw), 5),
            "by_stratum_delta": by_st,
            "enveda_delta": round(dataset_m7_delta(vec, base_mrr, obs, m7_w, "enveda_natural_products"), 5),
            "timsbench_delta": round(dataset_m7_delta(vec, base_mrr, obs, m7_w, "timsbench_plant_standards"), 5),
            "n_wins": n_wins,
            "n_losses": n_losses,
            "h_top1_count": h1_cnt,
            "h_top1_rate": round(h1_cnt / n_obs, 6),
        }

    def _mean_sig(lst: list[dict[str, float]]) -> dict[str, float]:
        if not lst:
            return {}
        keys = lst[0].keys()
        return {k: round(float(np.mean([d[k] for d in lst])), 4) for k in keys}

    return {
        "arm_name": arm_name,
        "base_m7": round(base_m7, 5),
        "base_unweighted": round(base_unw, 5),
        "ground_truth_duplicates_per_400_board": {
            "same_mol_key_total": int(sum(gt_same_mol_per_board)),
            "dup_ik14_keys_mean": round(float(np.mean(gt_dup_keys_per_board)), 3),
            "dup_ik14_keys_min": int(np.min(gt_dup_keys_per_board)),
            "dup_ik14_keys_max": int(np.max(gt_dup_keys_per_board)),
            "dup_ik14_excess_mols_mean": round(float(np.mean(gt_dup_pairs_per_board)), 3),
            "dup_ik14_excess_mols_total_20b": int(sum(gt_dup_pairs_per_board)),
        },
        "r1_collisions_per_400_board": {
            "dup_keys_mean": round(float(np.mean(r1_dup_keys_per_board)), 2),
            "dup_keys_min": int(np.min(r1_dup_keys_per_board)),
            "dup_keys_max": int(np.max(r1_dup_keys_per_board)),
            "dup_keys_total_20b": int(sum(r1_dup_keys_per_board)),
            "involved_mols_mean": round(float(np.mean(r1_involved_per_board)), 2),
            "involved_mols_min": int(np.min(r1_involved_per_board)),
            "involved_mols_max": int(np.max(r1_involved_per_board)),
            "involved_mols_total_20b": int(sum(r1_involved_per_board)),
            "excess_mols_mean": round(float(np.mean(r1_excess_per_board)), 2),
            "excess_mols_total_20b": int(sum(r1_excess_per_board)),
            "r1_vs_top5_hits_mean": round(float(np.mean(r1_vs_top5_hits_per_board)), 2),
            "r1_vs_top25_hits_mean": round(float(np.mean(r1_vs_top25_hits_per_board)), 2),
        },
        "collision_group_truth_breakdown": {
            "0_true_both_wrong": group_truth_counts[0],
            "1_true_single_owner": group_truth_counts[1],
            "2plus_true_gt_duplicate": group_truth_counts[2],
        },
        "colliding_query_truth_rank_hist": dict(loser_truth_rank_hist),
        "collision_by_stratum": {
            st: {"involved": stratum_collision_counts[st], "non_owner_truth_at_r2": stratum_loser_r2_counts[st]}
            for st in BAC.STRATA
        },
        "signal_separation_1true_pairs": {
            "n_pairs": pair_total,
            "owner_means": _mean_sig(owner_sigs),
            "collider_means": _mean_sig(collider_sigs),
            "owner_strictly_greater_rate": {
                ksig: round(pair_owner_wins[ksig] / pair_total, 4) if pair_total else 0.0
                for ksig in ("lib_r1", "eff_margin", "raw_margin", "eff_score_r1", "raw_score_r1", "sp_r1", "sp_margin", "promoted_r1")
            },
            "tie_rate": {
                ksig: round(pair_owner_wins[ksig + "_tie"] / pair_total, 4) if pair_total else 0.0
                for ksig in ("lib_r1", "eff_margin", "raw_margin", "eff_score_r1", "raw_score_r1", "sp_r1", "sp_margin", "promoted_r1")
            },
        },
        "oracles_and_naive_probes": {
            "oracle1_r1_best_single_owner": _summarize_vec(oracle1_mrr),
            "oracle2_r1_best_subset": _summarize_vec(oracle2_mrr),
            "oracle3_all_r1_vs_top25": _summarize_vec(oracle3_mrr),
            "naive_probe_lib_first_tau085": _summarize_vec(naive_lib_mrr),
            "naive_probe_eff_margin_tau085": _summarize_vec(naive_eff_mrr),
        },
        "board0_sample_cases": sample_cases,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "diag_collisions.json")
    args = ap.parse_args()

    t0 = time.time()
    BAD.assert_no_casmi([])
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)

    cache = capture_or_load_full_cache()
    obs = cache["obs"]
    m7_w = cache["m7_weights"]

    results = {}
    for arm_name in ("base_0501", "base_0501_w22b", "w22b_w20c_k1", "w22b_w20c_cal_r1"):
        results[arm_name] = analyze_arm(arm_name, obs, cache["arms"][arm_name], m7_w)

    report = {
        "schema_version": "w25b_diag_collisions/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "elapsed_s": round(time.time() - t0, 2),
        "arms": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Crisp stdout summary
    print("\n=== WAVE 25B PHASE-0 DIAGNOSTIC: BATCH COLLISIONS & ORACLE HEADROOM (boardsim_ac dev_2_3, 20x400) ===")
    for arm_name in ("w22b_w20c_k1", "w22b_w20c_cal_r1", "base_0501_w22b", "base_0501"):
        r = results[arm_name]
        gt = r["ground_truth_duplicates_per_400_board"]
        rc = r["r1_collisions_per_400_board"]
        tb = r["collision_group_truth_breakdown"]
        rh = r["colliding_query_truth_rank_hist"]
        orcs = r["oracles_and_naive_probes"]
        print(f"\n--- {arm_name} (base m7={r['base_m7']:.5f}, unw={r['base_unweighted']:.5f}) ---")
        print(f"  GT dup ik14 / 400-board: mean={gt['dup_ik14_keys_mean']} (min={gt['dup_ik14_keys_min']}, max={gt['dup_ik14_keys_max']}, excess_20b={gt['dup_ik14_excess_mols_total_20b']})")
        print(f"  R1 collisions / 400-board: dup_keys={rc['dup_keys_mean']} [{rc['dup_keys_min']}..{rc['dup_keys_max']}] (total 20b={rc['dup_keys_total_20b']}), involved={rc['involved_mols_mean']} [{rc['involved_mols_min']}..{rc['involved_mols_max']}] (excess={rc['excess_mols_mean']}/board), R1-vs-Top5={rc['r1_vs_top5_hits_mean']}/board, R1-vs-Top25={rc['r1_vs_top25_hits_mean']}/board")
        print(f"  Group truth: 0_true={tb['0_true_both_wrong']}, 1_true={tb['1_true_single_owner']}, 2+_true={tb['2plus_true_gt_duplicate']}")
        print(f"  Colliding query truth rank: {rh}")
        for oname, ov in orcs.items():
            sd = ov["by_stratum_delta"]
            print(
                f"  {oname:32s}: Δm7={ov['delta_m7']:+.5f} (Δunw={ov['delta_unweighted']:+.5f}) | "
                f"C1={sd['Class1_twins']:+.4f} C2A={sd['Class2A_coconut']:+.4f} C2B={sd['Class2B_unannot']:+.4f} "
                f"C3A={sd['Class3A_1hop']:+.4f} C3B={sd['Class3B_cluster']:+.4f} | "
                f"Ev={ov['enveda_delta']:+.5f} TB={ov['timsbench_delta']:+.5f} | W/L={ov['n_wins']}/{ov['n_losses']} H1={ov['h_top1_count']}"
            )
        ss = r["signal_separation_1true_pairs"]
        print(f"  Signal separation (n={ss['n_pairs']} 1-true pairs): owner>collider rate = {ss['owner_strictly_greater_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
