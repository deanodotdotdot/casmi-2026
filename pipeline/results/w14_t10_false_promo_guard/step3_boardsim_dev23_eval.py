#!/usr/bin/env python3
"""Wave 14 T10 — Step 3: Part A, Part B, and Part A+B Evaluation on `boardsim_ac --split dev_2_3` (0 CU).

Evaluates on `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1` (live Track 2 + live W13-C1,
`boardsim_ac` v2 `dev_2_3`, `20 x 400` boards, cluster-bootstrapped 95% CIs by `cluster_id`):
  1. Baseline (`21` `false_promo_reach_kills`: `16` C3A + `5` C3B).
  2. Part A (`compute_reach_promo_unlock_mask` + `admit_with_rank1_lock`):
     - Strict 5-fold nested OOF sweep around `tau_gap = 0.05` (both raw `gap_h2` and shortlist-z-scored `z_gap_h2`)
     - Fixed `gap_h2 > 0.05` (raw) and `z_gap_h2 > 0.05` (zscore)
     - Verifies Rank-1 lock (`H_top1 == 0.0000`, `Class1_twins == +0.00000`).
  3. Part B alone (`unpromote` and `soft_rank2` at best dual-family `tau_w13=0.0, tau_g2=0.0`, strictly `[eff_cut, 0.85)`).
  4. Part A + Part B combined.

Hard rules: 0 CU, `casmi_files_read = 0`, `sealed_1_3` NOT read here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.results.w14_t10_false_promo_guard import false_promo_guard as FPG
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score

OUT_DIR = Path(__file__).resolve().parent
PROFILE_NAME = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
STRATA = (
    "Class1_twins",
    "Class2A_coconut",
    "Class2B_unannot",
    "Class3A_1hop",
    "Class3B_cluster",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _cluster_bootstrap_ci(
    diff: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, float]:
    """Paired cluster-grouped bootstrap 95% CI matching boardsim_ac v2 (`cluster_id`)."""
    n = len(diff)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0, "n_clusters": 0}
    uniq_c, inv = np.unique(cluster_ids, return_inverse=True)
    n_c = len(uniq_c)
    c_sums = np.bincount(inv, weights=diff, minlength=n_c).astype(np.float64)
    c_cnts = np.bincount(inv, minlength=n_c).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    return {
        "mean": round(float(np.mean(diff)), 6),
        "ci_lo": round(float(np.percentile(boot_means, 2.5)), 6),
        "ci_hi": round(float(np.percentile(boot_means, 97.5)), 6),
        "n": int(n),
        "n_clusters": int(n_c),
    }


def precompute_boards_context(
    split: str = "dev_2_3",
    *,
    sealed_confirm_locked: bool = False,
) -> dict[str, Any]:
    """Precompute Stages 1-4 and baseline Stage-5 objects once across all 20 boards."""
    BAD.validate_split_lock(split, sealed_confirm_locked=sealed_confirm_locked)
    spec = BAC.profile_spec_from_json(PROFILE_NAME)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(
        manifest_full, split=split, sealed_confirm_locked=sealed_confirm_locked
    )
    boards = BAC.sample_virtual_boards(
        manifest_df,
        n_boards=BAC.DEFAULT_N_BOARDS,
        board_size=BAC.DEFAULT_BOARD_SIZE,
        base_seed=BAC.BASE_SEED,
    )
    ctx = BAC.BoardSimContext(manifest_df, tau_cluster=BAD.DEFAULT_TAU_CLUSTER, log=_log)
    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir)
    spec_sh = (
        ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
        if (spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0)
        else None
    )
    policy = spec.build_admission_policy()

    # Map (dataset, molecule_id) -> (cluster_id, deterministic 5-fold cluster fold)
    import hashlib
    cid_map = {
        (str(d), str(m)): str(c)
        for d, m, c in zip(manifest_df["dataset"], manifest_df["molecule_id"], manifest_df["cluster_id"])
    }
    fold_map = {
        k: int(hashlib.sha256(f"w14_t10_oof:{cid}".encode("utf-8")).hexdigest()[:8], 16) % 5
        for k, cid in cid_map.items()
    }

    records: list[dict[str, Any]] = []
    bdn_pairs_cache: dict[str, Any] = {}

    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        mol_pairs = [(str(ds), str(mid)) for ds, mid in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).to_numpy()
        board_id = int(board_df["board_id"].iat[0]) if "board_id" in board_df.columns else b_idx

        dfs, exclusions, lib_list, cut_list = [], [], [], []
        for (ds, mid), stratum in zip(mol_pairs, strata_arr):
            df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
            dfs.append(df_m)
            exclusions.append(excl)
            lib_m, cut_m = BAC._library_scores_and_cutoff(
                df_m,
                spec,
                is_twins=(stratum == "Class1_twins"),
                is_light_le348=ctx.mol_info[(ds, mid)]["is_light_le348"],
            )
            lib_list.append(lib_m)
            cut_list.append(cut_m)

        lens = [len(d) for d in dfs]
        offsets = np.cumsum([0] + lens)
        mol_arr = np.repeat(np.arange(n_mol, dtype=np.int64), lens)
        tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
        frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
        keys_arr = np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)])
        smiles_arr = np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)])
        fkeys_arr = np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)])
        lib_arr = np.concatenate([x for x in lib_list if len(x)])
        cut_arr = np.concatenate([x for x in cut_list if len(x)])

        if spec.batch_delta_net and len(tot_arr) > 0 and n_mol >= 2:
            cfg_bdn = BDN.RECOMMENDED_CONFIG
            spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
            pkey = f"b{board_id}"
            pairs = bdn_pairs_cache.get(pkey)
            if pairs is None:
                pairs = BDN.compute_batch_pairs(
                    spectra_list,
                    sim_mode=cfg_bdn.sim_mode,
                    min_matched=cfg_bdn.min_matched,
                    window_da=cfg_bdn.window_da,
                )
                bdn_pairs_cache[pkey] = pairs
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr,
                n_mol=n_mol,
                mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                tot=tot_arr,
                frank=frank_arr,
                keys=keys_arr,
                smiles=smiles_arr,
                formula_key=fkeys_arr,
                spectra=spectra_list,
                lib_sim=lib_arr,
                lib_cut=cut_arr,
                batch_ids=None,
                config=cfg_bdn,
                precomputed_batch_pairs={"__all__": pairs},
            )

        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            tkeys = ctx.mol_info[(ds, mid)]["truth_keys"]
            tot_m = np.nan_to_num(tot_arr[st:en], nan=-1e9)
            frank_m = frank_arr[st:en]
            lib_m = lib_arr[st:en]
            cut_m = cut_arr[st:en]
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm_base, prom_base = rank_score.order(mol0, tot_m, frank_m, lib_m, cut_m)
            is_promoted = bool(prom_base.any())
            is_c3 = stratum in ("Class3A_1hop", "Class3B_cluster")

            def _build_stage5(perm_use, prom_use):
                top_perm = perm_use[: BAC.CUT]
                sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
                f_m = df_m["formula"].to_numpy(dtype=np.float64)
                fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
                prior_m = df_m["prior"].to_numpy(dtype=np.float64)
                known_rows = []
                fk_to_f: dict[int, tuple[float, int]] = {}
                for rnk, idx in enumerate(top_perm, start=1):
                    ii = int(idx)
                    fki = int(fk_m[ii])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                    known_rows.append(
                        {
                            "molecule_id": mid,
                            "key": str(df_m["key"].iat[ii]),
                            "rank": rnk,
                            "score": float(tot_m[ii]),
                            "sp_plus_f": float(sp_f_m[ii]),
                            "prior": float(prior_m[ii]),
                            "formula_key": fki,
                            "formula_rank": int(frank_m[ii]),
                            "promoted": bool(prom_use[ii]),
                            "is_generated": False,
                            "source": "index",
                        }
                    )
                default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
                mode_tag = "twins" if stratum == "Class1_twins" else "noref"
                cond_tag = "B" if is_c3 else "A"
                raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
                if raw_novs:
                    parent_excl = set(exclusions[i]) | (ctx.e180_keys if spec.reach_exclude_e180_parents else set())
                    if stratum == "Class3B_cluster":
                        orig_df = ctx.mol_cands[(ds, mid)]
                        orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys)]
                        del_ranks: set[int] = set()
                        if not orig_b.empty:
                            o_idx = np.argsort(
                                -np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9),
                                kind="mergesort",
                            )
                            for rnk_1, ok in enumerate(orig_b["key"].astype(str).to_numpy()[o_idx][:15], start=1):
                                if ok in exclusions[i]:
                                    del_ranks.add(rnk_1)
                        surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]
                        filt_novs = BAD.filter_generated_by_parent_exclusion(
                            raw_novs,
                            parent_excl,
                            strict_tier3b=True,
                            deleted_seed_ranks=del_ranks,
                            surviving_top_seed_smiles=surv_smis,
                            fp_cache=ctx._fp_cache,
                        )
                    else:
                        filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl)
                else:
                    filt_novs = []
                if not filt_novs:
                    return known_rows, [], np.zeros(0, dtype=np.float64)
                novels = []
                for g in filt_novs:
                    f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    gc = dict(g)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                    novels.append(gc)
                k_sp = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
                k_f2 = [
                    float(df_m["flare_v2"].iat[int(idx)])
                    for idx in top_perm
                    if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))
                ]
                k_g2 = [
                    float(df_m["glacier_v2"].iat[int(idx)])
                    for idx in top_perm
                    if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))
                ]
                k_ctx = {
                    "max_known_sp": max(k_sp) if k_sp else 0.0,
                    "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                    "max_known_flare_v2": max(k_f2) if k_f2 else 0.0,
                    "max_known_glacier_v2": max(k_g2) if k_g2 else 0.0,
                    **LIR.known_rank_context(k_sp),
                }
                pkey_c = (
                    ds,
                    mode_tag,
                    cond_tag,
                    mid,
                    len(novels),
                    round(k_ctx["max_known_sp"], 4),
                    round(k_ctx["top1_known_sp"], 4),
                )
                probs = ctx._prob_cache.get(pkey_c)
                if probs is None:
                    X1 = LIR.extract_pool_features(novels, k_ctx, schema=spec_v1.feature_schema)
                    probs = spec_v1.predict_proba(X1)
                    if spec_sh is not None:
                        Xsh = LIR.extract_pool_features(novels, k_ctx, schema=spec_sh.feature_schema)
                        w_sh = float(spec.deep_reach_shift_blend_weight)
                        probs = (1.0 - w_sh) * probs + w_sh * spec_sh.predict_proba(Xsh)
                    ctx._prob_cache[pkey_c] = probs
                return known_rows, novels, probs

            known_base, nov_base, probs_base = _build_stage5(perm_base, prom_base)
            merged_base = (
                LIR.admit_specialist_candidates(known_base, nov_base, probs_base, policy, top_k=BAC.CUT)
                if nov_base
                else known_base
            )
            mrr_base = BAC._mrr_at_k([r["key"] for r in merged_base], tkeys, k=BAC.CUT)
            top1_base_hit = bool(merged_base and merged_base[0]["key"] in tkeys)

            # For promoted molecules, precompute:
            # 1) Part A gap_h2 (raw and zscore) + Rank-1-locked unlock MRR
            # 2) Part B dual-family marginal [eff_cut, 0.85) veto (unpromote & soft_rank2)
            gap_h2_raw = float("nan")
            gap_h2_z = float("nan")
            mrr_unlock_r1lock = mrr_base
            top1_unlock_hit = top1_base_hit
            is_base_kill = False
            mrr_partb_unprom = mrr_base
            mrr_partb_soft2 = mrr_base
            mrr_partab_unprom = mrr_base
            mrr_partab_soft2 = mrr_base
            partb_fired = False

            if is_promoted:
                # Extract raw W13-C1 h2, GLACIER v2, and shortlist mask (exact production scorer.py:587 parity)
                h2_m = df_m["w13c1_h2"].to_numpy(dtype=np.float64)
                g2_m = df_m["glacier_v2"].to_numpy(dtype=np.float64)
                in_sl_m = df_m["in_shortlist"].to_numpy(dtype=bool)

                _, g_raw_arr = FPG.compute_reach_promo_unlock_mask(
                    mol0, 1, prom_base, h2_m, in_shortlist=in_sl_m, tau_gap=-1e9, gap_mode="raw"
                )
                _, g_z_arr = FPG.compute_reach_promo_unlock_mask(
                    mol0, 1, prom_base, h2_m, in_shortlist=in_sl_m, tau_gap=-1e9, gap_mode="zscore"
                )
                gap_h2_raw = float(g_raw_arr[0])
                gap_h2_z = float(g_z_arr[0])

                # Rank-1 locked unlock at Places >= 2
                if nov_base:
                    merged_u = FPG.admit_with_rank1_lock(
                        known_base, nov_base, probs_base, policy, unlock_places_ge2=True, top_k=BAC.CUT
                    )
                    mrr_unlock_r1lock = BAC._mrr_at_k([r["key"] for r in merged_u], tkeys, k=BAC.CUT)
                    top1_unlock_hit = bool(merged_u and merged_u[0]["key"] in tkeys)

                if is_c3 and mrr_base == 0.0 and nov_base:
                    # Exact boardsim_ac definition of false_promo_reach_kill
                    unprom_k = [{**r, "promoted": False} for r in known_base]
                    merged_cf = LIR.admit_specialist_candidates(unprom_k, nov_base, probs_base, policy, top_k=BAC.CUT)
                    if BAC._mrr_at_k([r["key"] for r in merged_cf], tkeys, k=BAC.CUT) > 0.0:
                        is_base_kill = True

                # Part B: dual-family marginal [eff_cut, 0.85) veto (tau_w13=0.0, tau_g2=0.0), strictly in_shortlist
                veto_m = FPG.compute_marginal_veto_mask(
                    mol0, 1, lib_m, cut_m, h2_m, g2_m, in_shortlist=in_sl_m, tau_w13=0.0, tau_g2=0.0
                )
                if np.any(veto_m):
                    partb_fired = True
                    # Unpromote
                    lib_u = lib_m.copy()
                    lib_u[veto_m] = np.nan
                    perm_v, prom_v = rank_score.order(mol0, tot_m, frank_m, lib_u, cut_m)
                    k_v, n_v, p_v = _build_stage5(perm_v, prom_v)
                    m_v = LIR.admit_specialist_candidates(k_v, n_v, p_v, policy, top_k=BAC.CUT) if n_v else k_v
                    mrr_partb_unprom = BAC._mrr_at_k([r["key"] for r in m_v], tkeys, k=BAC.CUT)
                    # A+B (unpromote + unlock if still promoted)
                    if bool(prom_v.any()) and n_v:
                        m_ab = FPG.admit_with_rank1_lock(k_v, n_v, p_v, policy, unlock_places_ge2=True, top_k=BAC.CUT)
                        mrr_partab_unprom = BAC._mrr_at_k([r["key"] for r in m_ab], tkeys, k=BAC.CUT)
                    else:
                        mrr_partab_unprom = mrr_partb_unprom

                    # Soft rank-2 demotion
                    perm_s, prom_s = FPG.apply_soft_rank2_demotion(mol0, 1, perm_base, prom_base, veto_m)
                    k_s, n_s, p_s = _build_stage5(perm_s, prom_s)
                    m_s = LIR.admit_specialist_candidates(k_s, n_s, p_s, policy, top_k=BAC.CUT) if n_s else k_s
                    mrr_partb_soft2 = BAC._mrr_at_k([r["key"] for r in m_s], tkeys, k=BAC.CUT)
                    if bool(prom_s.any()) and n_s:
                        m_abs = FPG.admit_with_rank1_lock(k_s, n_s, p_s, policy, unlock_places_ge2=True, top_k=BAC.CUT)
                        mrr_partab_soft2 = BAC._mrr_at_k([r["key"] for r in m_abs], tkeys, k=BAC.CUT)
                    else:
                        mrr_partab_soft2 = mrr_partb_soft2

            records.append(
                {
                    "board_id": board_id,
                    "dataset": ds,
                    "molecule_id": mid,
                    "cluster_id": cid_map[(ds, mid)],
                    "fold": fold_map[(ds, mid)],
                    "stratum": stratum,
                    "is_promoted": is_promoted,
                    "is_base_kill": is_base_kill,
                    "gap_h2_raw": gap_h2_raw,
                    "gap_h2_z": gap_h2_z,
                    "mrr_base": float(mrr_base),
                    "mrr_unlock_r1lock": float(mrr_unlock_r1lock),
                    "top1_base_hit": top1_base_hit,
                    "top1_unlock_hit": top1_unlock_hit,
                    "partb_fired": partb_fired,
                    "mrr_partb_unprom": float(mrr_partb_unprom),
                    "mrr_partb_soft2": float(mrr_partb_soft2),
                    "mrr_partab_unprom": float(mrr_partab_unprom),
                    "mrr_partab_soft2": float(mrr_partab_soft2),
                }
            )

    return {"split": split, "records": pd.DataFrame(records)}


def summarize_arm(df: pd.DataFrame, mrr_cand: np.ndarray, unlocked_mask: np.ndarray, arm_name: str) -> dict[str, Any]:
    mrr_base = df["mrr_base"].to_numpy(dtype=np.float64)
    cids = df["cluster_id"].astype(str).to_numpy()
    strata = df["stratum"].astype(str).to_numpy()
    is_base_kill = df["is_base_kill"].to_numpy(dtype=bool)

    # A base false_promo_reach_kill is rescued if mrr_cand > 0.0
    kills_base = int(is_base_kill.sum())
    kills_rem = int(np.sum(is_base_kill & (mrr_cand <= 0.0)))
    kills_rescued = kills_base - kills_rem

    kills_c3a_base = int(np.sum(is_base_kill & (strata == "Class3A_1hop")))
    kills_c3a_rescued = int(np.sum(is_base_kill & (strata == "Class3A_1hop") & (mrr_cand > 0.0)))
    kills_c3b_base = int(np.sum(is_base_kill & (strata == "Class3B_cluster")))
    kills_c3b_rescued = int(np.sum(is_base_kill & (strata == "Class3B_cluster") & (mrr_cand > 0.0)))

    overall_ci = _cluster_bootstrap_ci(mrr_cand - mrr_base, cids)
    per_stratum: dict[str, Any] = {}
    for st in STRATA:
        m = strata == st
        per_stratum[st] = {
            "base_mrr": round(float(mrr_base[m].mean()), 6) if np.any(m) else 0.0,
            "cand_mrr": round(float(mrr_cand[m].mean()), 6) if np.any(m) else 0.0,
            "delta_ci": _cluster_bootstrap_ci(mrr_cand[m] - mrr_base[m], cids[m]),
        }

    # Check H_top1 on unlocked molecules
    t1_b = df["top1_base_hit"].to_numpy(dtype=bool)
    t1_u = np.where(unlocked_mask, df["top1_unlock_hit"].to_numpy(dtype=bool), t1_b)
    h_top1_harms = int(np.sum(t1_b & (~t1_u)))

    return {
        "arm": arm_name,
        "base_overall_mrr": round(float(mrr_base.mean()), 6),
        "cand_overall_mrr": round(float(mrr_cand.mean()), 6),
        "overall_delta_ci": overall_ci,
        "per_stratum": per_stratum,
        "kills_base": kills_base,
        "kills_remaining": kills_rem,
        "kills_rescued": kills_rescued,
        "kills_c3a_rescued": f"{kills_c3a_rescued}/{kills_c3a_base}",
        "kills_c3b_rescued": f"{kills_c3b_rescued}/{kills_c3b_base}",
        "n_unlocked_obs": int(unlocked_mask.sum()),
        "h_top1_harms": h_top1_harms,
    }


def main() -> int:
    t0 = time.time()
    pre = precompute_boards_context(split="dev_2_3", sealed_confirm_locked=False)
    df = pre["records"]
    mrr_base = df["mrr_base"].to_numpy(dtype=np.float64)
    mrr_u = df["mrr_unlock_r1lock"].to_numpy(dtype=np.float64)
    is_prom = df["is_promoted"].to_numpy(dtype=bool)
    g_raw = df["gap_h2_raw"].to_numpy(dtype=np.float64)
    g_z = df["gap_h2_z"].to_numpy(dtype=np.float64)
    folds = df["fold"].to_numpy(dtype=np.int64)

    # 1. Inspect the 21 base kills' gap distributions
    kills_df = df[df["is_base_kill"]].copy()
    kill_summary = (
        kills_df.groupby(["dataset", "molecule_id", "stratum"], as_index=False)
        .agg(
            n_obs=("board_id", "count"),
            gap_h2_raw=("gap_h2_raw", "first"),
            gap_h2_z=("gap_h2_z", "first"),
            mrr_unlock=("mrr_unlock_r1lock", "mean"),
        )
        .to_dict(orient="records")
    )

    # 2. Sweep Part A thresholds (raw gap_h2 and zscore gap_h2) + strict 5-fold nested OOF
    raw_grid = (0.0, 0.02, 0.05, 0.08, 0.10, 0.15)
    z_grid = (0.0, 0.05, 0.25, 0.50, 1.00, 1.50, 2.00)

    part_a_sweep: dict[str, Any] = {"raw_gap_h2": [], "zscore_gap_h2": []}
    for tau in raw_grid:
        ul = is_prom & np.isfinite(g_raw) & (g_raw > tau)
        mc = np.where(ul, mrr_u, mrr_base)
        part_a_sweep["raw_gap_h2"].append({"tau": tau, **summarize_arm(df, mc, ul, f"partA_raw_gt_{tau}")})
    for tau in z_grid:
        ul = is_prom & np.isfinite(g_z) & (g_z > tau)
        mc = np.where(ul, mrr_u, mrr_base)
        part_a_sweep["zscore_gap_h2"].append({"tau": tau, **summarize_arm(df, mc, ul, f"partA_z_gt_{tau}")})

    # Strict 5-fold nested OOF for Part A (raw around 0.05, and zscore)
    nested_oof_a: dict[str, Any] = {}
    for gname, g_arr, grid_vals in (
        ("raw_gap_h2", g_raw, raw_grid),
        ("zscore_gap_h2", g_z, z_grid),
    ):
        oof_mrr = mrr_base.copy()
        oof_ul = np.zeros(len(df), dtype=bool)
        chosen = []
        for tf in range(5):
            tr = folds != tf
            te = folds == tf
            best_tau = None
            best_gain = -1.0
            for tau in grid_vals:
                ul_tr = tr & is_prom & np.isfinite(g_arr) & (g_arr > tau)
                mc_tr = np.where(ul_tr, mrr_u, mrr_base)
                gain = float(np.mean(mc_tr[tr] - mrr_base[tr]))
                # Prefer tighter (higher) tau on ties
                if gain > best_gain + 1e-12 or (abs(gain - best_gain) <= 1e-12 and (best_tau is None or tau > best_tau)):
                    best_gain = gain
                    best_tau = tau
            chosen.append({"fold": tf, "chosen_tau": best_tau, "train_delta_mrr": round(best_gain, 6)})
            ul_te = te & is_prom & np.isfinite(g_arr) & (g_arr > float(best_tau))
            oof_ul |= ul_te
            oof_mrr = np.where(ul_te, mrr_u, oof_mrr)
        nested_oof_a[gname] = {
            "chosen_per_fold": chosen,
            "oof_summary": summarize_arm(df, oof_mrr, oof_ul, f"partA_nested_oof_{gname}"),
        }

    # 3. Compare Part A alone (locked raw gap_h2 > 0.05 & zscore gap_h2 > 0.05), Part B alone, and Part A+B
    ul_a_raw05 = is_prom & np.isfinite(g_raw) & (g_raw > 0.05)
    mc_a_raw05 = np.where(ul_a_raw05, mrr_u, mrr_base)

    ul_a_z05 = is_prom & np.isfinite(g_z) & (g_z > 0.05)
    mc_a_z05 = np.where(ul_a_z05, mrr_u, mrr_base)

    pb_fired = df["partb_fired"].to_numpy(dtype=bool)
    mc_b_unprom = df["mrr_partb_unprom"].to_numpy(dtype=np.float64)
    mc_b_soft2 = df["mrr_partb_soft2"].to_numpy(dtype=np.float64)

    mc_ab_unprom = np.where(pb_fired, df["mrr_partab_unprom"].to_numpy(dtype=np.float64), mc_a_raw05)
    mc_ab_soft2 = np.where(pb_fired, df["mrr_partab_soft2"].to_numpy(dtype=np.float64), mc_a_raw05)

    arm_comparisons = {
        "part_a_raw_gap_gt_0.05": summarize_arm(df, mc_a_raw05, ul_a_raw05, "part_a_raw_gap_gt_0.05"),
        "part_a_z_gap_gt_0.05": summarize_arm(df, mc_a_z05, ul_a_z05, "part_a_z_gap_gt_0.05"),
        "part_b_unpromote_w13_0_g2_0": summarize_arm(df, mc_b_unprom, np.zeros(len(df), dtype=bool), "part_b_unpromote_w13_0_g2_0"),
        "part_b_soft_rank2_w13_0_g2_0": summarize_arm(df, mc_b_soft2, np.zeros(len(df), dtype=bool), "part_b_soft_rank2_w13_0_g2_0"),
        "part_ab_unpromote": summarize_arm(df, mc_ab_unprom, ul_a_raw05, "part_ab_unpromote"),
        "part_ab_soft_rank2": summarize_arm(df, mc_ab_soft2, ul_a_raw05, "part_ab_soft_rank2"),
    }

    report = {
        "experiment": "w14_t10_boardsim_dev_2_3_eval",
        "profile": PROFILE_NAME,
        "split": "dev_2_3",
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "n_obs": int(len(df)),
        "base_kills_breakdown": kill_summary,
        "part_a_sweep": part_a_sweep,
        "part_a_nested_oof": nested_oof_a,
        "arm_comparisons": arm_comparisons,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = OUT_DIR / "boardsim_dev23_eval.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path} in {report['elapsed_s']}s")
    _log("Base kills unique molecules:")
    for kr in kill_summary:
        _log(f"  {kr}")
    _log("Arm comparisons on boardsim_ac dev_2_3:")
    for name, a in arm_comparisons.items():
        ci = a["overall_delta_ci"]
        c1 = a["per_stratum"]["Class1_twins"]["delta_ci"]["mean"]
        c2a = a["per_stratum"]["Class2A_coconut"]["delta_ci"]["mean"]
        c2b = a["per_stratum"]["Class2B_unannot"]["delta_ci"]["mean"]
        c3a = a["per_stratum"]["Class3A_1hop"]["delta_ci"]["mean"]
        c3b = a["per_stratum"]["Class3B_cluster"]["delta_ci"]["mean"]
        _log(
            f"  {name}: dMRR={ci['mean']:+.6f} [{ci['ci_lo']:+.6f}, {ci['ci_hi']:+.6f}] | "
            f"kills={a['kills_rescued']}/{a['kills_base']} (C3A={a['kills_c3a_rescued']}, C3B={a['kills_c3b_rescued']}) | "
            f"C1={c1:+.5f}, C2A={c2a:+.5f}, C2B={c2b:+.5f}, C3A={c3a:+.5f}, C3B={c3b:+.5f} | H_top1={a['h_top1_harms']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
