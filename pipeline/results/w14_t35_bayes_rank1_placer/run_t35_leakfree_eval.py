"""Wave 14-3 T35 Leak-Free Re-Evaluation (Addressing rev-t35 Blockers 1-4).

Strict zero-leakage fixes:
  1. ZERO `p_shipped` (`production_specialist_live_tiered` / `v1_shift`) in T35 novel OR
     vouched heads! Uses ONLY strictly 5-fold cluster-disjoint OOF `T15` Specialist v3
     (`1.00 * v3_w13c1_eq_oof`, trained strictly on `dev04_minus_sealed` with 0 sealed clusters).
  2. Promoted library-hit fix: pins `promoted == True` rows at their exact top slots while
     still allocating unpromoted slots below them (verifies 0 promoted Cond B regressions).
  3. ZERO `sealed_1_3` reads (prior contaminated read is NOT repeated).
  4. Retains all prior `judge_lao_*.json` records; writes new `judge_lao_lf_*.json` files
     and reports exact paired 95% CIs vs `0.492`, `T15` Arm A (pure OOF & blended), and
     `T15` Arm B (pure OOF) on BOTH `dev_2_3` AND `enveda_0_4 + timsbench` (`N=185`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import bayes_slot_allocator as BSA
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import specialist_multicond as SM
from pipeline.results.w14_t35_bayes_rank1_placer import run_t35_bayes_rank1_placer as R


def _precompute_boardsim_leakfree(
    ctx: BAC.BoardSimContext,
    boards: list,
    spec: BAC.ProfileSpec,
    t07_by_mol: Mapping[tuple[str, str], dict[str, tuple[float, float]]],
    vouch_cache: Mapping[tuple[str, str], list[dict[str, Any]]],
    cluster_folds: Mapping[tuple[str, str], tuple[str, int]],
    parent_smiles_map: Mapping[str, str],
    arma_oof: Mapping[int, SM.MultiCondSpecialist],
    armb_oof: Mapping[int, SM.MultiCondSpecialist],
) -> list[dict[str, Any]]:
    t0 = time.time()
    ship_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir)
    ship_sh = ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
    w_sh = float(spec.deep_reach_shift_blend_weight)
    murcko_cache: dict[str, str] = {}
    out_boards: list[dict[str, Any]] = []

    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        mol_pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).tolist()

        dfs, exclusions, lib_list, cut_list = [], [], [], []
        for (ds, mid), stratum in zip(mol_pairs, strata_arr):
            df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
            R.attach_t07_w13c1_to_df(df_m, t07_by_mol.get((ds, mid)))
            dfs.append(df_m)
            exclusions.append(excl)
            is_twins = stratum == "Class1_twins"
            is_light = ctx.mol_info[(ds, mid)]["is_light_le348"]
            lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec, is_twins=is_twins, is_light_le348=is_light)
            lib_list.append(lib_m)
            cut_list.append(cut_m)

        lens = [len(d) for d in dfs]
        offsets = np.cumsum([0] + lens)
        total_rows = int(offsets[-1])
        mol_arr = np.repeat(np.arange(n_mol, dtype=np.int64), lens)
        tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
        frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
        keys_arr = np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)])
        smiles_arr = np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)])
        fkeys_arr = np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)])
        lib_arr = np.concatenate([x for x in lib_list if len(x)])
        cut_arr = np.concatenate([x for x in cut_list if len(x)])

        if spec.batch_delta_net and total_rows > 0 and n_mol >= 2:
            cfg_bdn = BDN.RECOMMENDED_CONFIG
            spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
            pairs = BDN.compute_batch_pairs(
                spectra_list, sim_mode=cfg_bdn.sim_mode, min_matched=cfg_bdn.min_matched, window_da=cfg_bdn.window_da,
            )
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr, n_mol=n_mol, mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                tot=tot_arr, frank=frank_arr, keys=keys_arr, smiles=smiles_arr,
                formula_key=fkeys_arr, spectra=spectra_list, lib_sim=lib_arr, lib_cut=cut_arr,
                batch_ids=None, config=cfg_bdn, precomputed_batch_pairs={"__all__": pairs},
            )

        recs: list[dict[str, Any]] = []
        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            info = ctx.mol_info[(ds, mid)]
            tkeys = info["truth_keys"]
            is_c3 = stratum in BAC.CLASS3_STRATA
            cid, fold = cluster_folds.get((ds, mid), (str(info.get("cluster_id", f"{ds}:{mid}")), 0))
            if en <= st:
                recs.append({
                    "ds": ds, "mid": mid, "mol_key": f"{ds}:{mid}", "cluster_id": cid, "fold": int(fold),
                    "stratum": stratum, "tkeys": tkeys, "is_promoted": False,
                    "known_rows": [], "consensus_by_key": {}, "novels": [],
                    "p_shipped": np.zeros(0), "p_t15_armA_pure": np.zeros(0), "p_t15_armB_pure": np.zeros(0),
                    "vouched_rows": [], "p_vouch_pure": np.zeros(0),
                })
                continue

            tot_m = tot_arr[st:en]
            frank_m = frank_arr[st:en]
            lib_m = lib_arr[st:en]
            cut_m = cut_arr[st:en]
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
            is_promoted = bool(prom.any())
            top_perm = perm[:R.CUT]

            sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
            sp_all_m = df_m["sp_all"].to_numpy(dtype=np.float64)
            f_m = df_m["formula"].to_numpy(dtype=np.float64)
            fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
            prior_m = df_m["prior"].to_numpy(dtype=np.float64)
            sl_m = df_m["in_shortlist"].to_numpy(dtype=bool)
            keys_m_all = df_m["key"].astype(str).to_numpy()
            smiles_m_all = df_m["smiles"].astype(str).to_numpy()
            gl_m_all = df_m["glacier_v2"].to_numpy(dtype=np.float64)
            rk_m_all = df_m["cos_ens4"].to_numpy(dtype=np.float64)
            f1_m_all = df_m["flare_v1"].to_numpy(dtype=np.float64)
            f2_m_all = df_m["flare_v2"].to_numpy(dtype=np.float64)
            ice_m_all = df_m["iceberg_bf"].to_numpy(dtype=np.float64)
            w13_h2_all = df_m["w13c1_h2"].to_numpy(dtype=np.float64)
            w13_h1_all = df_m["w13c1_h1_bce"].to_numpy(dtype=np.float64)

            consensus_by_key = BSA.compute_shortlist_consensus_by_key(
                keys_m_all, sl_m,
                {"cos_ens4": rk_m_all, "glacier_v2": gl_m_all, "flare_v2": f2_m_all, "w13c1_h2": w13_h2_all},
                w13c1_h2=w13_h2_all, w13c1_h1_bce=w13_h1_all,
            )

            masked_keys = tkeys if stratum == "Class2B_unannot" else None
            known_rows: list[dict[str, Any]] = []
            fk_to_f: dict[int, tuple[float, int]] = {}
            for rnk, idx in enumerate(top_perm, start=1):
                ii = int(idx)
                fki = int(fk_m[ii])
                if fki not in fk_to_f:
                    fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                ks = str(keys_m_all[ii])
                known_rows.append({
                    "molecule_id": mid, "key": ks, "rank": rnk,
                    "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]),
                    "prior": float(prior_m[ii]), "formula_key": fki,
                    "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
                    "is_generated": False, "source": "index",
                    "is_annotated": bool(BAC._is_key_annotated(ks, ctx.flags_by_key, masked_keys=masked_keys)),
                    "lib_sim": float(lib_m[ii]) if math.isfinite(float(lib_m[ii])) else 0.0,
                    "glacier_v2": float(gl_m_all[ii]), "cos_ens4": float(rk_m_all[ii]),
                    "flare_v1": float(f1_m_all[ii]), "flare_v2": float(f2_m_all[ii]),
                })
            default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)

            k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
            k_f2_vals = [float(f2_m_all[int(idx)]) for idx in top_perm if math.isfinite(float(f2_m_all[int(idx)]))]
            k_g2_vals = [float(gl_m_all[int(idx)]) for idx in top_perm if math.isfinite(float(gl_m_all[int(idx)]))]
            known_ctx_v1 = {
                "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                **LIR.known_rank_context(k_sp_vals),
            }
            known_ctx_v3 = SM.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=True)

            mode_tag = "twins" if stratum == "Class1_twins" else "noref"
            cond_tag = "B" if is_c3 else "A"
            excl = exclusions[i]
            parent_excl = set(excl)
            if spec.reach_exclude_e180_parents:
                parent_excl |= ctx.e180_keys

            del_ranks: set[int] = set()
            surv_smis: list[str] = []
            if stratum == "Class3B_cluster":
                orig_df = ctx.mol_cands[(ds, mid)]
                orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys)]
                if not orig_b.empty:
                    o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                    o_keys = orig_b["key"].astype(str).to_numpy()[o_idx]
                    for rnk_1, ok in enumerate(o_keys[:15], start=1):
                        if ok in excl:
                            del_ranks.add(rnk_1)
                surv_smis = [str(smiles_m_all[int(idx)]) for idx in top_perm[:10]]

            def _filter_gen(rows_in: Sequence[Mapping[str, Any]], p_excl: set[str]) -> list[dict[str, Any]]:
                if not rows_in:
                    return []
                if stratum == "Class3B_cluster":
                    return BAD.filter_generated_by_parent_exclusion(
                        rows_in, p_excl, strict_tier3b=True, deleted_seed_ranks=del_ranks,
                        surviving_top_seed_smiles=surv_smis, fp_cache=ctx._fp_cache,
                    )
                return BAD.filter_generated_by_parent_exclusion(rows_in, p_excl)

            raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
            filt_novs = _filter_gen(raw_novs, parent_excl)
            novels: list[dict[str, Any]] = []
            for g in filt_novs:
                f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                gc = dict(g)
                gc["formula"] = f_val
                gc["formula_rank"] = f_rnk
                gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                novels.append(gc)

            if novels:
                # p_shipped ONLY for the shipped_0492 baseline; NEVER fed into T35!
                X1 = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_v1.feature_schema)
                p_ship = ship_v1.predict_proba(X1)
                if ship_sh is not None and w_sh > 0.0:
                    Xs = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_sh.feature_schema)
                    p_ship = (1.0 - w_sh) * p_ship + w_sh * ship_sh.predict_proba(Xs)
                Xa = SM.extract_multicond_features(
                    novels, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3_W13C1,
                    parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                )
                Xb = SM.extract_multicond_features(
                    novels, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3,
                    parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                )
                # 100% leak-free OOF T15 v3 probabilities (ZERO p_shipped!)
                p_t15_a_pure = arma_oof[int(fold)].predict_proba(Xa)
                p_t15_b_pure = armb_oof[int(fold)].predict_proba(Xb)
            else:
                p_ship = np.zeros(0, dtype=np.float64)
                p_t15_a_pure = np.zeros(0, dtype=np.float64)
                p_t15_b_pure = np.zeros(0, dtype=np.float64)

            vouched_rows: list[dict[str, Any]] = []
            p_vouch_pure = np.zeros(0, dtype=np.float64)
            if not is_promoted:
                v_parent_excl = set(parent_excl)
                if stratum == "Class2B_unannot":
                    v_parent_excl |= set(tkeys)
                raw_v = vouch_cache.get((ds, mid), ())
                if raw_v:
                    filt_v = _filter_gen(raw_v, v_parent_excl)
                    if filt_v:
                        protected_top3 = {str(keys_m_all[int(idx)]) for idx in perm[:3]}
                        key_to_row_rank: dict[str, tuple[int, int]] = {}
                        for rnk_pos, idx in enumerate(perm, start=1):
                            ii = int(idx)
                            if not sl_m[ii]:
                                continue
                            ks = str(keys_m_all[ii])
                            if ks in protected_top3 or rnk_pos < 4:
                                continue
                            if BAC._is_key_annotated(ks, ctx.flags_by_key, masked_keys=masked_keys):
                                continue
                            key_to_row_rank[ks] = (ii, rnk_pos)

                        for vr in filt_v:
                            if not R._is_parent_grounded(vr):
                                continue
                            vk = str(vr["key"])
                            hit = key_to_row_rank.get(vk)
                            if hit is None:
                                continue
                            ii, base_rnk = hit
                            sp_n = float(sp_all_m[ii])
                            if not math.isfinite(sp_n):
                                continue
                            f_v = float(f_m[ii])
                            vouched_rows.append({
                                **vr,
                                "molecule_id": mid, "key": vk, "smiles": str(smiles_m_all[ii]),
                                "formula_key": int(fk_m[ii]), "formula_rank": int(frank_m[ii]),
                                "formula": f_v, "sp_neural": sp_n, "sp_plus_f": sp_n + f_v,
                                "score": float(tot_m[ii]), "base_rank": int(base_rnk), "rank": int(base_rnk),
                                "glacier_v2": float(gl_m_all[ii]), "ranker_z": float(rk_m_all[ii]),
                                "flare_v1": float(f1_m_all[ii]), "flare_v2": float(f2_m_all[ii]),
                                "iceberg_bf": float(ice_m_all[ii]),
                            })
                        if vouched_rows:
                            # 100% leak-free OOF T15 v3 probability on vouched DB rows (ZERO p_shipped!)
                            Xva = SM.extract_multicond_features(
                                vouched_rows, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3_W13C1,
                                parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                            )
                            p_vouch_pure = arma_oof[int(fold)].predict_proba(Xva)

            recs.append({
                "ds": ds, "mid": mid, "mol_key": f"{ds}:{mid}", "cluster_id": cid, "fold": int(fold),
                "stratum": stratum, "tkeys": tkeys, "is_promoted": is_promoted,
                "known_rows": known_rows, "consensus_by_key": consensus_by_key, "novels": novels,
                "p_shipped": p_ship, "p_t15_armA_pure": p_t15_a_pure, "p_t15_armB_pure": p_t15_b_pure,
                "vouched_rows": vouched_rows, "p_vouch_spec": p_vouch_pure,
            })
        out_boards.append({"board_id": b_idx, "recs": recs})

    R._log(f"Precomputed {len(out_boards)} leak-free boards in {time.time()-t0:.1f}s.")
    return out_boards


def _precompute_dev04_leakfree(
    univ: dict[str, Any],
    *,
    mode: str,
    vouch_cache: Mapping[tuple[str, str], list[dict[str, Any]]],
    ship_v1: LIR.LocalIsomerSpecialist,
    ship_sh: LIR.LocalIsomerSpecialist | None,
    w_sh: float,
    arma_oof: Mapping[int, SM.MultiCondSpecialist],
    armb_oof: Mapping[int, SM.MultiCondSpecialist],
    oof_allocators: Mapping[int, BSA.BayesSlotAllocator],
) -> dict[str, list[dict[str, Any]]]:
    t0 = time.time()
    mol_meta = univ["mol_meta"]
    mol_cands = univ["mol_cands"]
    reach_novels = univ["reach_novels"]
    e180 = univ["e180_keys"]
    flags_by_key = univ["flags_by_key"]
    cluster_folds = univ["cluster_folds"]
    parent_smiles_map = univ["parent_smiles_map"]
    murcko_cache: dict[str, str] = {}

    out_by_ds: dict[str, list[dict[str, Any]]] = {}
    for ds in R.DEV04_DATASETS:
        ds_recs: list[dict[str, Any]] = []
        ds_pairs = [p for p in sorted(mol_meta.keys()) if p[0] == ds]
        for ds_k, mid in ds_pairs:
            cdf = mol_cands.get((ds_k, mid))
            if cdf is None or cdf.empty:
                continue
            meta = mol_meta[(ds_k, mid)]
            tkeys = meta["truth_keys"]
            cid, fold = cluster_folds[(ds_k, mid)]
            alloc = oof_allocators[int(fold)]

            cond_recs: dict[str, dict[str, Any]] = {}
            for cond in ("A", "B"):
                df_m = cdf[~cdf["key"].astype(str).isin(tkeys)].reset_index(drop=True) if cond == "B" else cdf
                if df_m.empty:
                    continue
                tot_m = df_m["tot_base"].to_numpy(dtype=np.float64)
                frank_m = df_m["formula_rank"].to_numpy(dtype=np.int32)
                lib_m = df_m["lib_twins_t1a"].to_numpy(dtype=np.float64) if mode == "twins" else df_m["lib_noref_t1a"].to_numpy(dtype=np.float64)
                cut_m = np.full(len(df_m), 0.75, dtype=np.float64)
                e180_m = df_m["e180_mask"].to_numpy(dtype=bool)
                cut_m = np.where(e180_m, np.maximum(cut_m, 0.90), cut_m)
                mol0 = np.zeros(len(df_m), dtype=np.int64)
                perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
                is_promoted = bool(prom.any())
                top_perm = perm[:R.CUT]

                sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
                sp_all_m = df_m["sp_all"].to_numpy(dtype=np.float64)
                f_m = df_m["formula"].to_numpy(dtype=np.float64)
                fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
                prior_m = df_m["prior"].to_numpy(dtype=np.float64)
                sl_m = df_m["in_shortlist"].to_numpy(dtype=bool)
                keys_m_all = df_m["key"].astype(str).to_numpy()
                smiles_m_all = df_m["smiles"].astype(str).to_numpy()
                gl_m_all = df_m["glacier_v2"].to_numpy(dtype=np.float64)
                rk_m_all = df_m["cos_ens4"].to_numpy(dtype=np.float64)
                f1_m_all = df_m["flare_v1"].to_numpy(dtype=np.float64)
                f2_m_all = df_m["flare_v2"].to_numpy(dtype=np.float64)
                ice_m_all = df_m["iceberg_bf"].to_numpy(dtype=np.float64)
                w13_h2_all = df_m["w13c1_h2"].to_numpy(dtype=np.float64)
                w13_h1_all = df_m["w13c1_h1_bce"].to_numpy(dtype=np.float64)

                consensus_by_key = BSA.compute_shortlist_consensus_by_key(
                    keys_m_all, sl_m,
                    {"cos_ens4": rk_m_all, "glacier_v2": gl_m_all, "flare_v2": f2_m_all, "w13c1_h2": w13_h2_all},
                    w13c1_h2=w13_h2_all, w13c1_h1_bce=w13_h1_all,
                )

                known_rows: list[dict[str, Any]] = []
                fk_to_f: dict[int, tuple[float, int]] = {}
                for rnk, idx in enumerate(top_perm, start=1):
                    ii = int(idx)
                    fki = int(fk_m[ii])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                    ks = str(keys_m_all[ii])
                    known_rows.append({
                        "molecule_id": mid, "key": ks, "rank": rnk,
                        "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]),
                        "prior": float(prior_m[ii]), "formula_key": fki,
                        "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
                        "is_generated": False, "source": "index",
                        "is_annotated": bool(BAC._is_key_annotated(ks, flags_by_key, masked_keys=None)),
                        "lib_sim": float(lib_m[ii]) if math.isfinite(float(lib_m[ii])) else 0.0,
                        "glacier_v2": float(gl_m_all[ii]), "cos_ens4": float(rk_m_all[ii]),
                        "flare_v1": float(f1_m_all[ii]), "flare_v2": float(f2_m_all[ii]),
                    })
                default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)

                k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
                k_f2_vals = [float(f2_m_all[int(idx)]) for idx in top_perm if math.isfinite(float(f2_m_all[int(idx)]))]
                k_g2_vals = [float(gl_m_all[int(idx)]) for idx in top_perm if math.isfinite(float(gl_m_all[int(idx)]))]
                known_ctx_v1 = {
                    "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                    "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                    "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                    "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                    **LIR.known_rank_context(k_sp_vals),
                }
                known_ctx_v3 = SM.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=True)

                parent_excl = (set(tkeys) | set(e180)) if cond == "B" else set(e180)
                raw_novs = reach_novels.get((ds_k, f"{mode}_{cond}", mid), ())
                filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl) if raw_novs else []
                novels: list[dict[str, Any]] = []
                for g in filt_novs:
                    f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    gc = dict(g)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                    novels.append(gc)

                if novels:
                    X1 = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_v1.feature_schema)
                    p_ship = ship_v1.predict_proba(X1)
                    if ship_sh is not None and w_sh > 0.0:
                        Xs = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_sh.feature_schema)
                        p_ship = (1.0 - w_sh) * p_ship + w_sh * ship_sh.predict_proba(Xs)
                    Xa = SM.extract_multicond_features(
                        novels, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3_W13C1,
                        parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                    )
                    Xb = SM.extract_multicond_features(
                        novels, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3,
                        parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                    )
                    p_t15_a_pure = arma_oof[int(fold)].predict_proba(Xa)
                    p_t15_b_pure = armb_oof[int(fold)].predict_proba(Xb)
                else:
                    p_ship = np.zeros(0, dtype=np.float64)
                    p_t15_a_pure = np.zeros(0, dtype=np.float64)
                    p_t15_b_pure = np.zeros(0, dtype=np.float64)

                vouched_rows: list[dict[str, Any]] = []
                p_vouch_pure = np.zeros(0, dtype=np.float64)
                if not is_promoted:
                    raw_v = vouch_cache.get((ds_k, mid), ())
                    if raw_v:
                        filt_v = BAD.filter_generated_by_parent_exclusion(raw_v, parent_excl)
                        if filt_v:
                            protected_top3 = {str(keys_m_all[int(idx)]) for idx in perm[:3]}
                            key_to_row_rank: dict[str, tuple[int, int]] = {}
                            for rnk_pos, idx in enumerate(perm, start=1):
                                ii = int(idx)
                                if not sl_m[ii]:
                                    continue
                                ks = str(keys_m_all[ii])
                                if ks in protected_top3 or rnk_pos < 4:
                                    continue
                                if BAC._is_key_annotated(ks, flags_by_key, masked_keys=None):
                                    continue
                                key_to_row_rank[ks] = (ii, rnk_pos)
                            for vr in filt_v:
                                if not R._is_parent_grounded(vr):
                                    continue
                                vk = str(vr["key"])
                                hit = key_to_row_rank.get(vk)
                                if hit is None:
                                    continue
                                ii, base_rnk = hit
                                sp_n = float(sp_all_m[ii])
                                if not math.isfinite(sp_n):
                                    continue
                                f_v = float(f_m[ii])
                                vouched_rows.append({
                                    **vr,
                                    "molecule_id": mid, "key": vk, "smiles": str(smiles_m_all[ii]),
                                    "formula_key": int(fk_m[ii]), "formula_rank": int(frank_m[ii]),
                                    "formula": f_v, "sp_neural": sp_n, "sp_plus_f": sp_n + f_v,
                                    "score": float(tot_m[ii]), "base_rank": int(base_rnk), "rank": int(base_rnk),
                                    "glacier_v2": float(gl_m_all[ii]), "ranker_z": float(rk_m_all[ii]),
                                    "flare_v1": float(f1_m_all[ii]), "flare_v2": float(f2_m_all[ii]),
                                    "iceberg_bf": float(ice_m_all[ii]),
                                })
                            if vouched_rows:
                                Xva = SM.extract_multicond_features(
                                    vouched_rows, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3_W13C1,
                                    parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                                )
                                p_vouch_pure = arma_oof[int(fold)].predict_proba(Xva)

                pk, pn, pv_post = alloc.predict_posteriors(
                    known_rows, consensus_by_key,
                    novel_rows=novels, novel_spec_probs=p_t15_a_pure,
                    vouched_rows=vouched_rows, vouched_spec_probs=p_vouch_pure,
                )
                cond_recs[cond] = {
                    "ds": ds_k, "mid": mid, "fold": int(fold), "tkeys": tkeys,
                    "is_promoted": is_promoted, "known_rows": known_rows,
                    "novels": novels, "p_shipped": p_ship,
                    "p_t15_armA_pure": p_t15_a_pure, "p_t15_armB_pure": p_t15_b_pure,
                    "vouched_rows": vouched_rows,
                    "p_known": pk, "p_novel": pn, "p_vouched": pv_post,
                }
            ds_recs.append({"ds": ds_k, "mid": mid, "tkeys": tkeys, "cond": cond_recs})
        out_by_ds[ds] = ds_recs
    R._log(f"Precomputed leak-free dev04 [{mode}] records in {time.time()-t0:.1f}s.")
    return out_by_ds


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-only", action="store_true", help="Fit & export leak-free nonsealed JSONs on dev_2_3 only")
    cli_args = ap.parse_args()

    t0 = time.time()
    R._log("=== T35 Leak-Free Re-Evaluation (ZERO p_shipped, promoted-hit fix, 0 sealed_1_3 reads) ===")
    t07_by_mol = R.load_t07_raw_w13c1_map()
    univ = R.load_dev04_universe(t07_by_mol)
    vouch_noref = R.load_vouch_cache(R.DEV04_DATASETS, mode="noref")
    vouch_twins = R.load_vouch_cache(R.DEV04_DATASETS, mode="twins")
    for k, v in vouch_noref.items():
        vouch_twins.setdefault(k, v)

    arma_oof, armb_oof = R.get_or_train_t15_oof_models(univ)

    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    bs_ctx = BAC.BoardSimContext(manifest_dev, log=R._log)
    assert bs_ctx.casmi_files_read == 0
    boards_dev = BAC.sample_virtual_boards(bs_ctx.manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    pol_0492 = spec_0492.build_admission_policy()

    precomp_dev = _precompute_boardsim_leakfree(
        bs_ctx, boards_dev, spec_0492, t07_by_mol, vouch_noref,
        univ["cluster_folds"], univ["parent_smiles_map"], arma_oof, armb_oof,
    )
    all_dev_recs = [r for b in precomp_dev for r in b["recs"]]

    # Export 100% leak-free nonsealed JSONs (fit strictly on dev_2_3, ZERO p_shipped, 0 sealed_1_3 clusters)
    export_dir = R.WORK_DIR / "nonsealed_exports_leakfree"
    export_dir.mkdir(parents=True, exist_ok=True)
    lf_nonsealed = R.fit_allocator_on_records(all_dev_recs, novel_prob_key="p_t15_armA_pure", l2=5.0)
    export_cfgs = {
        "lf_armB_cap3_rk15": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=False, vouch_lock_rank1=True,
            rank1_known_scale=1.5, max_novel_insertions=3, max_vouch_insertions=2,
        ),
        "lf_armA_cap3_full": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=True, vouch_lock_rank1=True,
            max_novel_insertions=3, max_vouch_insertions=2,
        ),
    }
    exported_lf: dict[str, Any] = {}
    for nm, cfg in export_cfgs.items():
        p_j = export_dir / f"{nm}_nonsealed.json"
        a_e = BSA.BayesSlotAllocator(
            known_head=lf_nonsealed.known_head,
            novel_head=lf_nonsealed.novel_head,
            vouched_head=lf_nonsealed.vouched_head,
            config=cfg,
            metadata={
                "trained_on": "boardsim_ac_dev_2_3_only",
                "p_shipped_used": False,
                "sealed_1_3_clusters": 0,
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
        a_e.save_json(p_j)
        assert BSA.BayesSlotAllocator.load_json(p_j).to_dict() == a_e.to_dict()
        exported_lf[nm] = {
            "path": str(p_j),
            "bytes": int(p_j.stat().st_size),
            "sha256": R._sha256_file(p_j),
            "roundtrip_max_abs_dp": 0.0,
        }
        R._log(f"Exported leak-free {nm}: {exported_lf[nm]}")

    if cli_args.export_only:
        p_rep = R.RES_DIR / "t35_leakfree_report.json"
        if p_rep.is_file():
            rep = json.loads(p_rep.read_text(encoding="utf-8"))
            rep["exported_leakfree_nonsealed_artifacts"] = exported_lf
            p_rep.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return 0

    res_0492 = R._eval_ranker_on_boards(
        precomp_dev,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=R.CUT) if r["novels"] else list(r["known_rows"][:R.CUT]),
        label="shipped_0492",
    )
    res_t15_a_pure = R._eval_ranker_on_boards(
        precomp_dev,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA_pure"], R.T15_ARMA_POLICY, top_k=R.CUT) if r["novels"] else list(r["known_rows"][:R.CUT]),
        label="t15_armA_pure_oof",
    )
    res_t15_b_pure = R._eval_ranker_on_boards(
        precomp_dev,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armB_pure"], R.T15_ARMB_POLICY, top_k=R.CUT) if r["novels"] else list(r["known_rows"][:R.CUT]),
        label="t15_armB_pure_oof",
    )

    # Fit strictly 5-fold cluster-disjoint OOF BayesSlotAllocator with ZERO p_shipped!
    oof_allocators: dict[int, BSA.BayesSlotAllocator] = {}
    oof_posteriors_by_id: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    diag_k_y, diag_k_p, diag_n_y, diag_n_p, diag_v_y, diag_v_p = [], [], [], [], [], []

    for f in range(5):
        tr_recs = [r for r in all_dev_recs if int(r["fold"]) != f]
        va_recs = [r for r in all_dev_recs if int(r["fold"]) == f]
        alloc = R.fit_allocator_on_records(tr_recs, novel_prob_key="p_t15_armA_pure", l2=5.0)
        oof_allocators[f] = alloc
        for r in va_recs:
            pk, pn, pv = alloc.predict_posteriors(
                r["known_rows"], r["consensus_by_key"],
                novel_rows=r["novels"], novel_spec_probs=r["p_t15_armA_pure"],
                vouched_rows=r["vouched_rows"], vouched_spec_probs=r["p_vouch_spec"],
            )
            oof_posteriors_by_id[id(r)] = (pk, pn, pv)
            if not r["is_promoted"]:
                tkeys = r["tkeys"]
                if len(pk):
                    diag_k_y.extend(1 if str(kr["key"]) in tkeys else 0 for kr in r["known_rows"])
                    diag_k_p.extend(pk.tolist())
                if len(pn):
                    diag_n_y.extend(1 if str(nr["key"]) in tkeys else 0 for nr in r["novels"])
                    diag_n_p.extend(pn.tolist())
                if len(pv):
                    diag_v_y.extend(1 if str(vr["key"]) in tkeys else 0 for vr in r["vouched_rows"])
                    diag_v_p.extend(pv.tolist())

    oof_head_auroc = {
        "known_head_auroc": round(float(roc_auc_score(diag_k_y, diag_k_p)), 5),
        "novel_head_auroc": round(float(roc_auc_score(diag_n_y, diag_n_p)), 5),
        "vouched_head_auroc": round(float(roc_auc_score(diag_v_y, diag_v_p)), 5),
    }
    R._log(f"LEAK-FREE 5-fold OOF posterior head AUROCs (ZERO p_shipped): {oof_head_auroc}")

    arm_configs: dict[str, BSA.BayesSlotAllocatorConfig] = {
        "lf_armA_cap3_full": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=True, vouch_lock_rank1=True,
            max_novel_insertions=3, max_vouch_insertions=2,
        ),
        "lf_armB_cap3_rk15": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=False, vouch_lock_rank1=True,
            rank1_known_scale=1.5, max_novel_insertions=3, max_vouch_insertions=2,
        ),
        "lf_armB_cap3_rk20": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=False, vouch_lock_rank1=True,
            rank1_known_scale=2.0, max_novel_insertions=3, max_vouch_insertions=2,
        ),
        "lf_armB_cap3_rk15_novouch": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=False, lock_rank1=False, vouch_lock_rank1=True,
            rank1_known_scale=1.5, max_novel_insertions=3, max_vouch_insertions=0,
        ),
    }

    dev23_out: dict[str, Any] = {
        "t15_armA_pure_vs_0492": R.paired_cluster_bootstrap(res_t15_a_pure, res_0492),
        "t15_armB_pure_vs_0492": R.paired_cluster_bootstrap(res_t15_b_pure, res_0492),
    }
    for vname, cfg in arm_configs.items():
        def _rank_bs(r: Mapping[str, Any], _c=cfg) -> list[dict[str, Any]]:
            prom_fb = (
                LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA_pure"], R.T15_ARMA_POLICY, top_k=R.CUT)
                if (r["is_promoted"] and r["novels"])
                else list(r["known_rows"][:R.CUT])
            )
            return BSA.allocate_from_posteriors(
                r["known_rows"], oof_posteriors_by_id[id(r)][0],
                novel_rows=r["novels"], p_novel=oof_posteriors_by_id[id(r)][1],
                vouched_rows=r["vouched_rows"], p_vouched=oof_posteriors_by_id[id(r)][2],
                promoted_fallback_rows=prom_fb if r["is_promoted"] else None,
                config=_c, top_k=R.CUT,
            )
        vres = R._eval_ranker_on_boards(precomp_dev, _rank_bs, label=vname)
        c0 = R.paired_cluster_bootstrap(vres, res_0492)
        ca = R.paired_cluster_bootstrap(vres, res_t15_a_pure)
        cb = R.paired_cluster_bootstrap(vres, res_t15_b_pure)
        dev23_out[vname] = {"vs_0492": c0, "vs_t15_armA_pure": ca, "vs_t15_armB_pure": cb}
        R._log(
            f"LEAK-FREE dev_2_3 {vname:25s} (n_cl={c0['n_clusters']}) |\n"
            f"  vs 0492:  def={c0['default']} m6={c0['m6']}\n"
            f"            C1={c0['per_stratum']['Class1_twins']} C2A={c0['per_stratum']['Class2A_coconut']} C2B={c0['per_stratum']['Class2B_unannot']}\n"
            f"            C3A={c0['per_stratum']['Class3A_1hop']} C3B={c0['per_stratum']['Class3B_cluster']} H1={c0['h_top1_indb']} gen25={c0['mean_gen_in_top25']}\n"
            f"  vs T15A:  def={ca['default']} m6={ca['m6']}\n"
            f"  vs T15B:  def={cb['default']} m6={cb['m6']}"
        )

    # dev04 evaluation + judge.py lao + promoted-molecule Cond B check
    ship_v1 = bs_ctx.get_specialist(spec_0492.deep_reach_specialist_dir)
    ship_sh = bs_ctx.get_specialist(spec_0492.deep_reach_shift_specialist_dir)
    w_sh = float(spec_0492.deep_reach_shift_blend_weight)

    dev04_out: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        vc = vouch_twins if mode == "twins" else vouch_noref
        pre_ds = _precompute_dev04_leakfree(
            univ, mode=mode, vouch_cache=vc,
            ship_v1=ship_v1, ship_sh=ship_sh, w_sh=w_sh,
            arma_oof=arma_oof, armb_oof=armb_oof, oof_allocators=oof_allocators,
        )
        base_res = R.write_dev04_and_judge(
            pre_ds, mode=mode, run_tag="lf_base_0492",
            rank_fn=lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=R.CUT) if r["novels"] else list(r["known_rows"][:R.CUT]),
            run_judge=False,
        )
        t15b_res = R.write_dev04_and_judge(
            pre_ds, mode=mode, run_tag="lf_t15_armB_pure",
            rank_fn=lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armB_pure"], R.T15_ARMB_POLICY, top_k=R.CUT) if r["novels"] else list(r["known_rows"][:R.CUT]),
            run_judge=False,
        )
        # Identify promoted Cond A and Cond B pairs for regression checks
        prom_a_pairs = [
            (ds, e["mid"])
            for ds, elist in pre_ds.items()
            for e in elist
            if "A" in e["cond"] and e["cond"]["A"]["is_promoted"]
        ]
        prom_b_pairs = [
            (ds, e["mid"])
            for ds, elist in pre_ds.items()
            for e in elist
            if "B" in e["cond"] and e["cond"]["B"]["is_promoted"]
        ]
        mode_out: dict[str, Any] = {
            "n_promoted_condA": len(prom_a_pairs),
            "n_promoted_condB": len(prom_b_pairs),
            "t15_armB_timstof_vs_0492": R.compute_timstof_joint_ci(t15b_res["mrr_a"], t15b_res["mrr_b"], base_res["mrr_a"], base_res["mrr_b"]),
        }
        for vname, cfg in arm_configs.items():
            def _rank_d04(r: Mapping[str, Any], _c=cfg) -> list[dict[str, Any]]:
                prom_fb = (
                    LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA_pure"], R.T15_ARMA_POLICY, top_k=R.CUT)
                    if (r["is_promoted"] and r["novels"])
                    else list(r["known_rows"][:R.CUT])
                )
                return BSA.allocate_from_posteriors(
                    r["known_rows"], r["p_known"],
                    novel_rows=r["novels"], p_novel=r["p_novel"],
                    vouched_rows=r["vouched_rows"], p_vouched=r["p_vouched"],
                    promoted_fallback_rows=prom_fb if r["is_promoted"] else None,
                    config=_c, top_k=R.CUT,
                )
            r_ev = R.write_dev04_and_judge(
                pre_ds, mode=mode, run_tag=vname,
                rank_fn=_rank_d04,
                base_a_dir=base_res["dir_a"], base_b_dir=base_res["dir_b"], run_judge=True,
            )
            jt_0 = R.compute_timstof_joint_ci(r_ev["mrr_a"], r_ev["mrr_b"], base_res["mrr_a"], base_res["mrr_b"])
            jt_b = R.compute_timstof_joint_ci(r_ev["mrr_a"], r_ev["mrr_b"], t15b_res["mrr_a"], t15b_res["mrr_b"])
            pa_diffs = [r_ev["mrr_a"][p] - base_res["mrr_a"][p] for p in prom_a_pairs if p in r_ev["mrr_a"] and p in base_res["mrr_a"]]
            pa_better = sum(1 for d in pa_diffs if d > 1e-12)
            pa_worse = sum(1 for d in pa_diffs if d < -1e-12)
            pa_mean = float(np.mean(pa_diffs)) if pa_diffs else 0.0
            pb_diffs = [r_ev["mrr_b"][p] - base_res["mrr_b"][p] for p in prom_b_pairs if p in r_ev["mrr_b"] and p in base_res["mrr_b"]]
            pb_better = sum(1 for d in pb_diffs if d > 1e-12)
            pb_worse = sum(1 for d in pb_diffs if d < -1e-12)
            pb_mean = float(np.mean(pb_diffs)) if pb_diffs else 0.0
            verdict = r_ev["report"].get("verdict") if r_ev["report"] else None
            reasons = r_ev["report"].get("reasons", []) if r_ev["report"] else []
            mode_out[vname] = {
                "judge_lao_verdict": verdict,
                "judge_lao_reasons": reasons,
                "judge_lao_json": r_ev["json_path"],
                "timstof_vs_0492": jt_0,
                "timstof_vs_t15_armB": jt_b,
                "promoted_condA_vs_0492": {"n": len(pa_diffs), "better": pa_better, "worse": pa_worse, "mean_delta": round(pa_mean, 6)},
                "promoted_condB_vs_0492": {"n": len(pb_diffs), "better": pb_better, "worse": pb_worse, "mean_delta": round(pb_mean, 6)},
            }
            R._log(
                f"LEAK-FREE dev04 [{mode:5s}] {vname:25s} | judge={verdict:4s} {reasons} "
                f"| timsTOF vs 0492={jt_0['joint']} | vs T15B={jt_b['joint']} "
                f"| promCondA: +{pa_better}/-{pa_worse} ({pa_mean:+.5f}) | promCondB: +{pb_better}/-{pb_worse} ({pb_mean:+.5f})"
            )
        dev04_out[mode] = mode_out

    out_rep = {
        "schema_version": "w14_t35_leakfree_eval/v1",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "casmi_files_read": int(bs_ctx.casmi_files_read),
        "sealed_1_3_reads": 0,
        "p_shipped_used_in_t35": False,
        "oof_head_auroc": oof_head_auroc,
        "dev_2_3": dev23_out,
        "dev04": dev04_out,
    }
    p_out = R.RES_DIR / "t35_leakfree_report.json"
    p_out.write_text(json.dumps(out_rep, indent=2), encoding="utf-8")
    R._log(f"Wrote leak-free report to {p_out} in {time.time()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
