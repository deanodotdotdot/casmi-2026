#!/usr/bin/env python3
"""Upgrade 0 (Wave 23B): Exact Coupled `boardsim_ac dev_2_3` (`20 x 400`, `m7_probes`) +
Real `637-NP` Class 3A/3B Joint Synergy Evaluation of `w22b_libguard` (`a4b_dem_b2_s25_t95`)
+ `w20c_mass_vnp_v2` (`w20c_5b`, `k1` and `cal_r1`), with & without `unblock_overridden`.

Zero GPU compute (0.0 CU). Reuses verified Phase-2 T4 neural scores from
`/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2/top25_neural_scores_dev23.parquet`
(`SHA-256 9ea32e62073077f0...`) and exact production `library_match.order_with_promotion_guard`.
Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1.txt` overlap.
"""
from __future__ import annotations

import argparse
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
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E
from pipeline.results.w19a_mass_vnp import placement_utils as PU
from pipeline.results.w20c_mass_vnp_v2 import eval_w20c_cal_r1_oof as CAL_R1
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (
    make_c1_sensitivity_presets,
)

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w23b_mass_vnp_v3_reach"
W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")

LIB_GATE = 0.80
TAU_LOCK = 0.95
R1_LIB_GATE = 0.60
TAU1 = 9.0
PS1_MIN = 0.0
GUARD_NAME = "a4b_dem_b2_s25_t95"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _capture_0501_and_w22b_on_boards(
    bctx: BAC.BoardSimContext,
    boards: list[pd.DataFrame],
    manifest_bs: pd.DataFrame,
    luts: Mapping[str, Any],
    *,
    tag: str,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Capture exact post-BDN / post-order / post-deep_reach Top-25 rows for BOTH:
      - `base_0501` (exact shipped `0.501`, `library_promotion_guard=None`)
      - `base_0501_w22b` (exact shipped `0.501` + `library_promotion_guard="a4b_dem_b2_s25_t95"`)
    Verifies 0.000e+00 parity of BOTH arms against `BAC.evaluate_profile_across_boards`.
    """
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

    # Pre-run BDN once per board and cache post-BDN scores (identical for base_0501 and base_0501_w22b
    # because w22b runs strictly after BDN at the ordering step!).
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
    log(f"  [{tag}] Pre-computed post-BDN arrays for {len(boards)} boards in {time.time() - t_b0:.1f}s")

    spec_v1 = bctx.get_specialist(spec_now13.deep_reach_specialist_dir)
    spec_sh = bctx.get_specialist(spec_now13.deep_reach_shift_specialist_dir)
    policy = spec_now13.build_admission_policy()

    obs_meta: list[dict[str, Any]] = []
    arms_captured: dict[str, list[dict[str, Any]]] = {}

    for arm_name, guard_name in (("base_0501", None), ("base_0501_w22b", GUARD_NAME)):
        t_a = time.time()
        captured_rows: list[dict[str, Any]] = []
        cap_mrr: list[float] = []
        n_kills = 0
        n_overridden = 0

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
                    })

                if en <= st:
                    captured_rows.append({
                        "top25_keys": [],
                        "shortlist_keys": [],
                        "lib_max": 0.0,
                        "is_promoted": False,
                        "was_base_promoted": False,
                        "overridden_by_guard": False,
                        "base_mrr": 0.0,
                    })
                    cap_mrr.append(0.0)
                    continue

                tot_m = tot_arr[st:en]
                frank_m = frank_arr[st:en]
                lib_m = lib_arr[st:en]
                cut_m = cut_arr[st:en]
                lib_max = float(np.nanmax(lib_m)) if np.isfinite(lib_m).any() else 0.0
                was_base_prom = bool((np.isfinite(lib_m) & (lib_m >= cut_m)).any())
                mol0 = np.zeros(en - st, dtype=np.int64)

                if guard_name is None:
                    perm, prom = orig_order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
                else:
                    perm, prom = library_match.order_with_promotion_guard(
                        mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m,
                        library_promotion_guard=guard_name,
                    )
                is_promoted = bool(prom.any())
                overridden = bool(was_base_prom and (not is_promoted))
                if overridden:
                    n_overridden += 1
                top_perm = perm[:BAC.CUT]

                sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
                f_m = df_m["formula"].to_numpy(dtype=np.float64)
                fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
                prior_m = df_m["prior"].to_numpy(dtype=np.float64)
                known_rows = []
                fk_to_f = {}
                for rnk, idx in enumerate(top_perm, start=1):
                    ii = int(idx)
                    fki = int(fk_m[ii])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                    known_rows.append({
                        "molecule_id": mid, "key": str(df_m["key"].iat[ii]), "rank": rnk,
                        "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]),
                        "prior": float(prior_m[ii]), "formula_key": fki,
                        "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
                        "is_generated": False, "source": "index",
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
                    if is_c3 and is_promoted and any(str(g.get("key", "")) in tkeys_set for g in novels):
                        n_kills += 1
                else:
                    merged = list(known_rows)

                final_keys = [str(r["key"]) for r in merged]
                mv = PU.mrr_at_k(final_keys, tkeys_set, k=BAC.CUT)
                cap_mrr.append(mv)
                sl_keys = sorted(set(df_m.loc[df_m["in_shortlist"].to_numpy(dtype=bool), "key"].astype(str).tolist()))

                captured_rows.append({
                    "top25_keys": final_keys,
                    "shortlist_keys": sl_keys,
                    "lib_max": round(lib_max, 6),
                    "is_promoted": is_promoted,
                    "was_base_promoted": was_base_prom,
                    "overridden_by_guard": overridden,
                    "base_mrr": round(mv, 8),
                })

        arms_captured[arm_name] = captured_rows
        log(
            f"  [{tag}] Captured {arm_name} ({len(captured_rows)} obs, overridden={n_overridden}, "
            f"c3_promo_kills={n_kills}) in {time.time() - t_a:.1f}s"
        )

    return obs_meta, arms_captured


def capture_or_load_w22b_caches() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build or load exact `base_0501` + `base_0501_w22b` caches for BOTH `20x400` boardsim
    and `637-NP` Class 3A/3B, verifying bit-exact `0.000e+00` parity of `base_0501` against
    W20C's verified baseline caches!"""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    bs_path = WORK_DIR / "boardsim_0501_w22b_cache.json"
    np_path = WORK_DIR / "np_class3_0501_w22b_cache.json"
    if bs_path.is_file() and np_path.is_file():
        bs = json.loads(bs_path.read_text(encoding="utf-8"))
        np_bs = json.loads(np_path.read_text(encoding="utf-8"))
        if (
            bs.get("schema_version") == "w23b_boardsim_0501_w22b/v1"
            and np_bs.get("schema_version") == "w23b_np_class3_0501_w22b/v1"
        ):
            log(f"Loaded cached 0501+w22b baselines ({bs_path.name}, {np_path.name})")
            return bs, np_bs

    m7_data = json.loads(PU.M7_PROBES_JSON.read_text(encoding="utf-8"))
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    BAD.assert_no_casmi(manifest_bs["dataset"].astype(str).unique().tolist())

    boards_canon = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )
    log("Building exact 0.501 (`lse_fiora_v2`) spectral LUTs once...")
    luts = PU._build_luts_0501_and_w18e()

    # 1. Canonical 20x400 boards
    obs_canon, arms_canon = _capture_0501_and_w22b_on_boards(bctx, boards_canon, manifest_bs, luts, tag="canon_20x400")

    # Verify bit-exact parity of base_0501 against W20C verified cache!
    ref_bs = json.loads((W20C_CACHE_DIR / "boardsim_baselines_cache.json").read_text(encoding="utf-8"))
    m_new = np.array([r["base_mrr"] for r in arms_canon["base_0501"]], dtype=np.float64)
    m_ref = np.array([r["base_mrr"] for r in ref_bs["arms"]["base_0501"]], dtype=np.float64)
    max_diff_bs = float(np.max(np.abs(m_new - m_ref)))
    assert max_diff_bs == 0.0, f"PARITY FAILURE canon base_0501 vs W20C cache: max_diff={max_diff_bs}"
    for r_new, r_ref in zip(arms_canon["base_0501"], ref_bs["arms"]["base_0501"]):
        assert r_new["top25_keys"] == r_ref["top25_keys"], "top25_keys mismatch on canon base_0501!"
    log(f"  [PARITY] canon base_0501 vs W20C cache: max_abs_diff = {max_diff_bs:.1e}, 8000/8000 top25_keys IDENTICAL!")

    # 2. Real 637-NP Class 3A/3B boards (exact same 4-board split as PU.capture_np_class3_baselines)
    queries_df = pd.read_parquet(W20C_CACHE_DIR / "queries_dev23.parquet")
    np_src_set = {"enveda_0_4", "timsbench", "gnps_timstof_coconut"}
    np_q = queries_df[queries_df["stratum_source"].astype(str).isin(np_src_set)].sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    assert len(np_q) == 637

    def _canon_coh(ds: str, src: str) -> str:
        if ds == "enveda_natural_products" or src == "enveda_0_4":
            return "enveda_natural_products"
        if ds == "timsbench_plant_standards" or src == "timsbench":
            return "timsbench_plant_standards"
        return "gnps_timstof_coconut"

    coh_map = {
        (str(r.dataset), str(r.molecule_id)): _canon_coh(str(r.dataset), str(r.stratum_source))
        for r in np_q.itertuples(index=False)
    }
    rng = np.random.default_rng(BAC.BASE_SEED + 1901)
    perm = rng.permutation(len(np_q))
    half = (len(np_q) + 1) // 2
    halves = [np_q.iloc[perm[:half]], np_q.iloc[perm[half:]]]
    boards_np: list[pd.DataFrame] = []
    bid = 0
    for st in ("Class3A_1hop", "Class3B_cluster"):
        for h_df in halves:
            boards_np.append(pd.DataFrame({
                "board_id": bid,
                "dataset": h_df["dataset"].astype(str).to_numpy(),
                "molecule_id": h_df["molecule_id"].astype(str).to_numpy(),
                "stratum": st,
            }))
            bid += 1

    obs_np, arms_np = _capture_0501_and_w22b_on_boards(bctx, boards_np, manifest_bs, luts, tag="np_637_c3")
    for om in obs_np:
        om["cohort"] = coh_map[(str(om["dataset"]), str(om["molecule_id"]))]

    ref_np = json.loads((W20C_CACHE_DIR / "np_class3_baselines_cache.json").read_text(encoding="utf-8"))
    mn_new = np.array([r["base_mrr"] for r in arms_np["base_0501"]], dtype=np.float64)
    mn_ref = np.array([r["base_mrr"] for r in ref_np["arms"]["base_0501"]], dtype=np.float64)
    max_diff_np = float(np.max(np.abs(mn_new - mn_ref)))
    assert max_diff_np == 0.0, f"PARITY FAILURE NP637 base_0501 vs W20C cache: max_diff={max_diff_np}"
    log(f"  [PARITY] NP637 base_0501 vs W20C cache: max_abs_diff = {max_diff_np:.1e}!")

    bs_payload = {
        "schema_version": "w23b_boardsim_0501_w22b/v1",
        "split": "dev_2_3",
        "n_boards": 20,
        "board_size": 400,
        "n_obs": len(obs_canon),
        "m7_weights": m7_data["weights"],
        "obs": obs_canon,
        "arms": arms_canon,
    }
    np_payload = {
        "schema_version": "w23b_np_class3_0501_w22b/v1",
        "split": "dev_2_3",
        "n_np_molecules": 637,
        "n_obs": len(obs_np),
        "obs": obs_np,
        "arms": arms_np,
    }
    bs_path.write_text(json.dumps(bs_payload) + "\n", encoding="utf-8")
    np_path.write_text(json.dumps(np_payload) + "\n", encoding="utf-8")
    return bs_payload, np_payload


def _eval_system(
    *,
    name: str,
    obs: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    db_vec_obs: Sequence[Sequence[float]],
    np3a_recs: Sequence[Mapping[str, Any]],
    np3b_recs: Sequence[Mapping[str, Any]],
    out_luts: Mapping[str, Mapping],
    mode: str,  # "none" | "k1" | "cal_r1"
    unblock_overridden: bool = False,
    unblock_r1_too: bool = False,
) -> dict[str, Any]:
    """Evaluate one system (`base` / `w22b` / `+w20c_k1` / `+w20c_cal_r1` / `+unblock_overridden`)
    on canonical `20x400` boardsim AND real `637-NP` Class 3A/3B using strict 5-fold OOF `out_luts`."""
    n_obs = len(obs)
    cmrr = np.zeros(n_obs, dtype=np.float64)
    cr1 = np.zeros(n_obs, dtype=bool)
    diag: dict[str, Any] = {
        "n_obs_inserted": 0,
        "n_inserted_total": 0,
        "n_r1": 0,
        "n_r2": 0,
        "n_r3": 0,
        "n_unblocked_eligible": 0,
        "n_unblocked_inserted": 0,
        "unblocked_by_stratum": {st: {"eligible": 0, "inserted": 0, "mrr_gain": 0.0, "n_wins": 0, "n_losses": 0, "r1_harm": 0} for st in BAC.STRATA},
    }

    for idx, (om, ar) in enumerate(zip(obs, arm_rows)):
        ts = frozenset(om["truth_keys"])
        st_name = str(om["stratum"])
        base_m = float(ar["base_mrr"])
        base_top1_hit = bool(ar["top25_keys"] and ar["top25_keys"][0] in ts)

        if mode == "none":
            cmrr[idx] = base_m
            cr1[idx] = base_top1_hit
            continue

        lm = float(ar["lib_max"])
        is_prom = bool(ar["is_promoted"])
        is_overridden_band = (LIB_GATE <= lm < TAU_LOCK) and (not is_prom)
        can_run = (lm < LIB_GATE) or (unblock_overridden and is_overridden_band)

        if unblock_overridden and is_overridden_band:
            diag["n_unblocked_eligible"] += 1
            diag["unblocked_by_stratum"][st_name]["eligible"] += 1

        if not can_run:
            cmrr[idx] = base_m
            cr1[idx] = base_top1_hit
            continue

        f = str(om["fold"])
        vcond = PU.STRATUM_TO_VIRT_COND[st_name]
        vc = out_luts[f].get((vcond, str(om["dataset"]), str(om["molecule_id"])), ())
        if not vc:
            cmrr[idx] = base_m
            cr1[idx] = base_top1_hit
            continue

        eff_lib_gate = TAU_LOCK if (unblock_overridden and is_overridden_band) else LIB_GATE
        if mode == "k1":
            fk, info = W20C_E.place_tiered_keep1_bounded(
                ar["top25_keys"],
                db_vec_obs[idx],
                vc,
                lib_max=lm,
                lib_gate=eff_lib_gate,
                db_shortlist_keys=frozenset(ar["shortlist_keys"]),
                k2=2, tau2=3.0, k3=1, tau3=3.0, k_tail=0,
            )
            info["n_r1"] = 0
        elif mode == "cal_r1":
            eff_r1_gate = TAU_LOCK if (unblock_overridden and unblock_r1_too and is_overridden_band) else R1_LIB_GATE
            fk, info = CAL_R1.place_cal_r1_with_lib_gate(
                ar["top25_keys"],
                db_vec_obs[idx],
                vc,
                lib_max=lm,
                lib_gate=eff_lib_gate,
                r1_lib_gate=eff_r1_gate,
                db_shortlist_keys=frozenset(ar["shortlist_keys"]),
                tau1=TAU1, ps1_min=PS1_MIN, k2=2, tau2=3.0, k3=1, tau3=3.0,
            )
        else:
            raise ValueError(mode)

        mv = PU.mrr_at_k(fk, ts, k=25)
        r1h = bool(fk and fk[0] in ts)
        cmrr[idx] = mv
        cr1[idx] = r1h
        if info["n_inserted"] > 0:
            diag["n_obs_inserted"] += 1
            diag["n_inserted_total"] += int(info["n_inserted"])
            diag["n_r1"] += int(info.get("n_r1", 0))
            diag["n_r2"] += int(info.get("n_r2", 0))
            diag["n_r3"] += int(info.get("n_r3", 0))
            if unblock_overridden and is_overridden_band:
                diag["n_unblocked_inserted"] += 1
                us = diag["unblocked_by_stratum"][st_name]
                us["inserted"] += 1
                diff = mv - base_m
                us["mrr_gain"] += diff
                if diff > 1e-12:
                    us["n_wins"] += 1
                elif diff < -1e-12:
                    us["n_losses"] += 1
                if base_top1_hit and (not r1h):
                    us["r1_harm"] += 1

    # Also evaluate real 637-NP Class 3A / 3B
    def _eval_np(recs: Sequence[Mapping[str, Any]], vcond: str) -> tuple[np.ndarray, dict[str, int]]:
        mrrs = np.zeros(len(recs), dtype=np.float64)
        d_np = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_unblocked_eligible": 0, "n_unblocked_inserted": 0}
        for j, rec in enumerate(recs):
            if mode == "none":
                mrrs[j] = float(rec["base_mrr"])
                continue
            lm = float(rec["lib_max"])
            is_prom = bool(rec["is_promoted"])
            is_over = (LIB_GATE <= lm < TAU_LOCK) and (not is_prom)
            can_run = (lm < LIB_GATE) or (unblock_overridden and is_over)
            if unblock_overridden and is_over:
                d_np["n_unblocked_eligible"] += 1
            if not can_run:
                mrrs[j] = float(rec["base_mrr"])
                continue
            vc = out_luts[str(rec["fold"])].get((vcond, str(rec["dataset"]), str(rec["molecule_id"])), ())
            if not vc:
                mrrs[j] = float(rec["base_mrr"])
                continue
            eff_lib_gate = TAU_LOCK if (unblock_overridden and is_over) else LIB_GATE
            if mode == "k1":
                fk, info = W20C_E.place_tiered_keep1_bounded(
                    rec["top25_keys"], rec["db_top25_n"], vc,
                    lib_max=lm, lib_gate=eff_lib_gate,
                    db_shortlist_keys=rec["shortlist_set"],
                    k2=2, tau2=3.0, k3=1, tau3=3.0, k_tail=0,
                )
                info["n_r1"] = 0
            else:
                eff_r1_gate = TAU_LOCK if (unblock_overridden and unblock_r1_too and is_over) else R1_LIB_GATE
                fk, info = CAL_R1.place_cal_r1_with_lib_gate(
                    rec["top25_keys"], rec["db_top25_n"], vc,
                    lib_max=lm, lib_gate=eff_lib_gate, r1_lib_gate=eff_r1_gate,
                    db_shortlist_keys=rec["shortlist_set"],
                    tau1=TAU1, ps1_min=PS1_MIN, k2=2, tau2=3.0, k3=1, tau3=3.0,
                )
            mrrs[j] = PU.mrr_at_k(fk, rec["truth_set"], k=25)
            if info["n_inserted"] > 0:
                d_np["n_inserted"] += 1
                d_np["n_r1"] += int(info.get("n_r1", 0))
                d_np["n_r2"] += int(info.get("n_r2", 0))
                d_np["n_r3"] += int(info.get("n_r3", 0))
                if unblock_overridden and is_over:
                    d_np["n_unblocked_inserted"] += 1
        return mrrs, d_np

    np3a_mrr, d3a = _eval_np(np3a_recs, "3a")
    np3b_mrr, d3b = _eval_np(np3b_recs, "3b")
    for st in BAC.STRATA:
        diag["unblocked_by_stratum"][st]["mrr_gain"] = round(float(diag["unblocked_by_stratum"][st]["mrr_gain"]), 5)

    return {
        "name": name,
        "cmrr": cmrr,
        "cr1": cr1,
        "np3a": np3a_mrr,
        "np3b": np3b_mrr,
        "diag": diag,
        "np3_diag": {"3a": d3a, "3b": d3b},
    }


def _build_np_recs(np_bs: Mapping[str, Any], arm_name: str, key_to_cv2: Mapping, db_max_cv2: Mapping) -> dict[str, list[dict[str, Any]]]:
    """Attach `is_promoted`, `overridden_by_guard`, `db_top25_n`, `shortlist_set`, `truth_set` to NP-637 records."""
    np_c3 = W19A_E.build_real_np_class3_records(np_bs, arm_name, key_to_cv2, db_max_cv2)
    # Map (stratum, dataset, molecule_id) -> raw arm_row to carry is_promoted/overridden_by_guard
    row_by_key = {
        (str(o["stratum"]), str(o["dataset"]), str(o["molecule_id"])): r
        for o, r in zip(np_bs["obs"], np_bs["arms"][arm_name])
    }
    for st_key, st_name in (("np_3a", "Class3A_1hop"), ("np_3b", "Class3B_cluster")):
        for rec in np_c3[st_key]:
            raw = row_by_key[(st_name, str(rec["dataset"]), str(rec["molecule_id"]))]
            rec["is_promoted"] = bool(raw["is_promoted"])
            rec["overridden_by_guard"] = bool(raw.get("overridden_by_guard", False))
            k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
            rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
            rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
            rec["truth_set"] = frozenset(rec["truth_keys"])
    return np_c3


def _summarize_against_ref(
    cand: Mapping[str, Any],
    ref: Mapping[str, Any],
    obs: Sequence[Mapping[str, Any]],
    presets: Mapping[str, Mapping[str, float]],
    np3a_base_recs: Sequence[Mapping[str, Any]],
    np3b_base_recs: Sequence[Mapping[str, Any]],
    c_3a: np.ndarray,
    c_3b: np.ndarray,
    ref_canon_by_st: Mapping[str, float],
    *,
    n_boot: int = 2000,
) -> dict[str, Any]:
    m7_w = presets["m7_probes"]
    cs = PU.summarize_coupled_vs_baseline(cand["cmrr"], ref["cmrr"], cand["cr1"], ref["cr1"], obs, m7_w, n_boot=n_boot)
    # Also compute all C1-sensitivity presets
    res_c = PU._make_bac_result_dict(cand["cmrr"], obs, profile=cand["name"])
    res_r = PU._make_bac_result_dict(ref["cmrr"], obs, profile=ref["name"])
    sens = BAC.compute_expected_board_mrr(res_c, res_r, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]

    np3a_res = W20C_E._summarize_np3(cand["np3a"], np3a_base_recs, c_3a, cand["np3_diag"]["3a"])
    np3b_res = W20C_E._summarize_np3(cand["np3b"], np3b_base_recs, c_3b, cand["np3_diag"]["3b"])
    np_matched = W19A_E._compute_np_matched_m7(cs, ref_canon_by_st, np3a_res, np3b_res, m7_w)

    m7 = cs["m7_probes"]
    bs = cs["by_stratum"]
    return {
        "canon_m7": round(float(m7["mean_cand"]), 5),
        "canon_delta": round(float(m7["delta"]), 5),
        "canon_ci95": [round(float(m7["ci_lo"]), 5), round(float(m7["ci_hi"]), 5)],
        "ci_pos": bool(float(m7["ci_lo"]) > 0.0),
        "by_stratum_mean": {k: round(float(bs[k]["mean_cand"]), 5) for k in BAC.STRATA},
        "by_stratum_delta": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
        "by_stratum_ci95": {k: [round(float(bs[k]["ci_lo"]), 5), round(float(bs[k]["ci_hi"]), 5)] for k in BAC.STRATA},
        "c1_sensitivity": {
            pk: {
                "mean_cand": round(float(pv["mean_cand"]), 5),
                "delta": round(float(pv["delta"]), 5),
                "ci95": [round(float(pv["ci_lo"]), 5), round(float(pv["ci_hi"]), 5)],
                "ci_pos": bool(float(pv["ci_lo"]) > 0.0),
            }
            for pk, pv in sens.items()
        },
        "enveda_delta": round(float(cs["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
        "timsbench_delta": round(float(cs["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
        "h_top1": round(float(cs["H_top1_overall"]), 6),
        "h_top1_count": int(cs["H_top1_count"]),
        "h_top1_by_stratum": cs["H_top1_by_stratum"],
        "np_bal_m7": np_matched["variants"]["balanced_np"]["m7_cand"],
        "np_bal_delta": np_matched["variants"]["balanced_np"]["delta_vs_base"],
        "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
        "np_pool637_delta": np_matched["variants"]["pooled_np_637"]["delta_vs_base"],
        "diagnostics": cand["diag"],
        "np3_diag": cand["np3_diag"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "upgrade0_w22b_w20c_synergy.json")
    args = ap.parse_args()

    t0 = time.time()
    BAD.assert_no_casmi([])
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)

    # 1. Capture or load exact base_0501 + base_0501_w22b boardsim & NP-637 baselines
    bs, np_bs = capture_or_load_w22b_caches()
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)

    # 2. Load verified W20C Phase-2 neural scores & build exact regime-blind 5-fold OOF Stage-2 LUT
    log(f"Loading W20C Phase-2 neural scores from {W20C_CACHE_DIR}...")
    queries_df = pd.read_parquet(W20C_CACHE_DIR / "queries_dev23.parquet")
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())
    top25_5b = pd.read_parquet(W20C_CACHE_DIR / "top25_5b_dev23.parquet")
    w20c_neural_raw = pd.read_parquet(W20C_CACHE_DIR / "top25_neural_scores_dev23.parquet")

    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    w20c_neural = W20C_E._attach_db_aligned_score(w20c_neural_raw, anchors, cv2_cfg)
    w5b_sinfo = W20C_E._build_system_luts("w20c_5b", top25_5b, w20c_neural, queries_df, W20C_E.W20C_5B_FEAT_COLS, uniq_folds)
    out_luts_5b = w5b_sinfo["regime_blind_oof"]["out_luts"]

    # Prepare per-arm db_vec_obs and NP-637 records
    arm_meta: dict[str, dict[str, Any]] = {}
    for arm_name in ("base_0501", "base_0501_w22b"):
        arows = bs["arms"][arm_name]
        db_vec = [
            [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
            for o, r in zip(obs, arows)
        ]
        np_c3 = _build_np_recs(np_bs, arm_name, key_to_cv2, db_max_cv2)
        arm_meta[arm_name] = {"arm_rows": arows, "db_vec_obs": db_vec, "np_c3": np_c3}

    c_3a = np.asarray([str(r["cohort"]) for r in arm_meta["base_0501"]["np_c3"]["np_3a"]], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in arm_meta["base_0501"]["np_c3"]["np_3b"]], dtype=object)

    # 3. Evaluate all systems
    specs = [
        ("0_base_0501", "base_0501", "none", False, False),
        ("1_w22b_libguard", "base_0501_w22b", "none", False, False),
        ("2_w20c_v2_k1", "base_0501", "k1", False, False),
        ("3_w20c_v2_cal_r1", "base_0501", "cal_r1", False, False),
        ("4_w22b_plus_w20c_v2_k1", "base_0501_w22b", "k1", False, False),
        ("5_w22b_plus_w20c_v2_cal_r1", "base_0501_w22b", "cal_r1", False, False),
        ("6_w22b_plus_w20c_v2_k1_unblock_overridden", "base_0501_w22b", "k1", True, False),
        ("7_w22b_plus_w20c_v2_cal_r1_unblock_overridden", "base_0501_w22b", "cal_r1", True, False),
        ("8_w22b_plus_w20c_v2_cal_r1_unblock_r1_too", "base_0501_w22b", "cal_r1", True, True),
    ]

    evals: dict[str, dict[str, Any]] = {}
    for sname, arm_name, mode, unb, unb_r1 in specs:
        am = arm_meta[arm_name]
        evals[sname] = _eval_system(
            name=sname,
            obs=obs,
            arm_rows=am["arm_rows"],
            db_vec_obs=am["db_vec_obs"],
            np3a_recs=am["np_c3"]["np_3a"],
            np3b_recs=am["np_c3"]["np_3b"],
            out_luts=out_luts_5b,
            mode=mode,
            unblock_overridden=unb,
            unblock_r1_too=unb_r1,
        )

    base_ev = evals["0_base_0501"]
    base_canon_by_st = {st: float(base_ev["cmrr"][strata_arr == st].mean()) for st in BAC.STRATA}
    np3a_base_recs = arm_meta["base_0501"]["np_c3"]["np_3a"]
    np3b_base_recs = arm_meta["base_0501"]["np_c3"]["np_3b"]

    # Summarize every system vs 0_base_0501
    vs_base: dict[str, Any] = {}
    for sname, ev in evals.items():
        vs_base[sname] = _summarize_against_ref(
            ev, base_ev, obs, presets, np3a_base_recs, np3b_base_recs, c_3a, c_3b, base_canon_by_st, n_boot=args.n_boot
        )

    # Hard parity assertions against published W22B & W20C numbers!
    assert abs(vs_base["0_base_0501"]["canon_m7"] - 0.50289) < 1e-5, f"base_0501 mismatch: {vs_base['0_base_0501']['canon_m7']}"
    assert abs(vs_base["1_w22b_libguard"]["canon_delta"] - 0.00417) < 3e-5, f"w22b delta mismatch: {vs_base['1_w22b_libguard']['canon_delta']}"
    assert abs(vs_base["2_w20c_v2_k1"]["canon_m7"] - 0.50777) < 2e-5, f"w20c_k1 mismatch: {vs_base['2_w20c_v2_k1']['canon_m7']}"
    assert abs(vs_base["3_w20c_v2_cal_r1"]["canon_m7"] - 0.50933) < 2e-5, f"w20c_cal_r1 mismatch: {vs_base['3_w20c_v2_cal_r1']['canon_m7']}"
    log("  [PARITY ALL PASS] base_0501 (0.50289), w22b (+0.00417), w20c_k1 (0.50777), w20c_cal_r1 (0.50933)!")

    # Head-to-head paired comparisons (w22b+w20c vs each component, and unblock_overridden vs current gate)
    h2h_pairs = [
        ("4_w22b_plus_w20c_v2_k1", "1_w22b_libguard"),
        ("4_w22b_plus_w20c_v2_k1", "2_w20c_v2_k1"),
        ("5_w22b_plus_w20c_v2_cal_r1", "1_w22b_libguard"),
        ("5_w22b_plus_w20c_v2_cal_r1", "3_w20c_v2_cal_r1"),
        ("6_w22b_plus_w20c_v2_k1_unblock_overridden", "4_w22b_plus_w20c_v2_k1"),
        ("6_w22b_plus_w20c_v2_k1_unblock_overridden", "1_w22b_libguard"),
        ("7_w22b_plus_w20c_v2_cal_r1_unblock_overridden", "5_w22b_plus_w20c_v2_cal_r1"),
        ("7_w22b_plus_w20c_v2_cal_r1_unblock_overridden", "1_w22b_libguard"),
        ("8_w22b_plus_w20c_v2_cal_r1_unblock_r1_too", "7_w22b_plus_w20c_v2_cal_r1_unblock_overridden"),
    ]
    h2h: dict[str, Any] = {}
    for ca, cb in h2h_pairs:
        ref_by_st = {st: float(evals[cb]["cmrr"][strata_arr == st].mean()) for st in BAC.STRATA}
        h2h[f"{ca}__vs__{cb}"] = _summarize_against_ref(
            evals[ca], evals[cb], obs, presets, np3a_base_recs, np3b_base_recs, c_3a, c_3b, ref_by_st, n_boot=args.n_boot
        )

    # Additivity / super-additivity breakdown
    d_w22b = vs_base["1_w22b_libguard"]["canon_delta"]
    d_k1 = vs_base["2_w20c_v2_k1"]["canon_delta"]
    d_r1 = vs_base["3_w20c_v2_cal_r1"]["canon_delta"]
    additivity = {
        "w22b_plus_k1_current_gate": {
            "sum_individual": round(d_w22b + d_k1, 5),
            "joint_actual": vs_base["4_w22b_plus_w20c_v2_k1"]["canon_delta"],
            "interaction_delta": round(vs_base["4_w22b_plus_w20c_v2_k1"]["canon_delta"] - (d_w22b + d_k1), 5),
        },
        "w22b_plus_cal_r1_current_gate": {
            "sum_individual": round(d_w22b + d_r1, 5),
            "joint_actual": vs_base["5_w22b_plus_w20c_v2_cal_r1"]["canon_delta"],
            "interaction_delta": round(vs_base["5_w22b_plus_w20c_v2_cal_r1"]["canon_delta"] - (d_w22b + d_r1), 5),
        },
        "w22b_plus_k1_unblock_overridden": {
            "sum_individual": round(d_w22b + d_k1, 5),
            "joint_actual": vs_base["6_w22b_plus_w20c_v2_k1_unblock_overridden"]["canon_delta"],
            "interaction_delta": round(vs_base["6_w22b_plus_w20c_v2_k1_unblock_overridden"]["canon_delta"] - (d_w22b + d_k1), 5),
        },
        "w22b_plus_cal_r1_unblock_overridden": {
            "sum_individual": round(d_w22b + d_r1, 5),
            "joint_actual": vs_base["7_w22b_plus_w20c_v2_cal_r1_unblock_overridden"]["canon_delta"],
            "interaction_delta": round(vs_base["7_w22b_plus_w20c_v2_cal_r1_unblock_overridden"]["canon_delta"] - (d_w22b + d_r1), 5),
        },
    }

    report = {
        "schema_version": "w23b_upgrade0_w22b_w20c_synergy/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "n_boot": int(args.n_boot),
        "params": {
            "guard": GUARD_NAME,
            "lib_gate": LIB_GATE,
            "tau_lock": TAU_LOCK,
            "r1_lib_gate": R1_LIB_GATE,
            "tau1": TAU1,
            "ps1_min": PS1_MIN,
        },
        "systems_vs_base_0501": vs_base,
        "head_to_head": h2h,
        "additivity": additivity,
        "elapsed_s": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Print crisp summary table
    print("\n=== UPGRADE 0: JOINT w22b_libguard + w20c_mass_vnp_v2 (boardsim_ac dev_2_3, 20x400, m7_probes) ===", flush=True)
    hdr = f"{'System':48s} | {'m7':>7s} | {'Δbase':>8s} | {'95% CI':>19s} | {'C1':>7s} | {'C2A':>7s} | {'C3A':>7s} | {'C3B':>7s} | {'NPbalΔ':>7s} | {'H1':>7s} | {'m6s1Δ':>7s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for sname, r in vs_base.items():
        sd = r["by_stratum_delta"]
        ci = f"[{r['canon_ci95'][0]:+.5f},{r['canon_ci95'][1]:+.5f}]"
        m6d = r["c1_sensitivity"]["m6_sub1_calibrated"]["delta"]
        print(
            f"{sname:48s} | {r['canon_m7']:7.5f} | {r['canon_delta']:+8.5f} | {ci:>19s} | "
            f"{sd['Class1_twins']:+7.4f} | {sd['Class2A_coconut']:+7.4f} | {sd['Class3A_1hop']:+7.4f} | {sd['Class3B_cluster']:+7.4f} | "
            f"{r['np_bal_delta']:+7.4f} | {r['h_top1']:7.5f} | {m6d:+7.4f}",
            flush=True,
        )
    print("\n=== UNBLOCK_OVERRIDDEN DIAGNOSTICS ===", flush=True)
    for k in ("6_w22b_plus_w20c_v2_k1_unblock_overridden", "7_w22b_plus_w20c_v2_cal_r1_unblock_overridden", "8_w22b_plus_w20c_v2_cal_r1_unblock_r1_too"):
        d = vs_base[k]["diagnostics"]
        print(f"  {k}: eligible={d['n_unblocked_eligible']}, inserted={d['n_unblocked_inserted']}, by_stratum={d['unblocked_by_stratum']}", flush=True)
    print("\n=== HEAD-TO-HEAD UNBLOCK vs CURRENT GATE ===", flush=True)
    for hk in (
        "6_w22b_plus_w20c_v2_k1_unblock_overridden__vs__4_w22b_plus_w20c_v2_k1",
        "7_w22b_plus_w20c_v2_cal_r1_unblock_overridden__vs__5_w22b_plus_w20c_v2_cal_r1",
        "8_w22b_plus_w20c_v2_cal_r1_unblock_r1_too__vs__7_w22b_plus_w20c_v2_cal_r1_unblock_overridden",
    ):
        r = h2h[hk]
        print(f"  {hk}: Δm7={r['canon_delta']:+.5f} {r['canon_ci95']} | C1={r['by_stratum_delta']['Class1_twins']:+.5f} | C3A={r['by_stratum_delta']['Class3A_1hop']:+.5f} | C3B={r['by_stratum_delta']['Class3B_cluster']:+.5f} | H1={r['h_top1']:.6f} ({r['h_top1_count']})", flush=True)
    print(f"\nWrote {args.out_json} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
