"""Wave 14 Task Card T19 (E09): Fast, exact `boardsim_ac` evaluation of
Non-Congener (Tanimoto < 0.60) Promiscuity Margin & Within-Batch BDN Library Corroboration.

Strict guardrails:
  - 0 CU, local CPU only.
  - ZERO reads of `build/evaluation/casmi*`.
  - Default `--split dev_2_3`; `sealed_1_3` requires `--sealed-confirm-locked` and is ONLY
    run once after all `dev04` and `dev_2_3` gates pass cleanly.
  - NEVER touches `lib_sim >= 0.85`.
  - Strictly within each 400-molecule board (`batch_ids = None` -> 1 isolated board per eval).
  - Exact `0.000000` baseline parity verified against `boardsim_ac.evaluate_profile_across_boards`
    on board 0.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score

OUT_DIR = Path(__file__).resolve().parent
DEFAULT_PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
TAU_GAP_GRID: tuple[float, ...] = (0.02, 0.03, 0.05, 0.08, 0.10, 0.15)
MODES: tuple[str, ...] = ("unpromote", "soft_rank2")
CORROB_MODES: tuple[str, ...] = ("bdn_any", "bdn_anchor", "no_corrob")


def _score_one_mol(
    ctx: BAC.BoardSimContext,
    spec: BAC.ProfileSpec,
    spec_v1,
    spec_sh,
    policy,
    ds: str,
    mid: str,
    stratum: str,
    df_m,
    excl: set[str],
    tot_m: np.ndarray,
    frank_m: np.ndarray,
    lib_m: np.ndarray,
    cut_m: np.ndarray,
    perm: np.ndarray,
    prom: np.ndarray,
) -> tuple[float, bool, bool]:
    """Exact Stage 3 + Stage 5 scoring for one molecule on a board.
    Returns `(mrr_val, is_false_promo_c3, is_false_promo_reach_kill)`."""
    info = ctx.mol_info[(ds, mid)]
    tkeys = info["truth_keys"]
    is_c3 = stratum in BAC.CLASS3_STRATA
    is_promoted = bool(prom.any())
    fp_c3 = bool(is_c3 and is_promoted)

    top_perm = perm[: BAC.CUT]
    keys_m = df_m["key"].to_numpy(dtype=object)[top_perm]
    if not spec.deep_reach or spec_v1 is None or policy is None:
        return BAC._mrr_at_k([str(k) for k in keys_m.tolist()], tkeys, k=BAC.CUT), fp_c3, False

    sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
    f_m = df_m["formula"].to_numpy(dtype=np.float64)
    fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
    prior_m = df_m["prior"].to_numpy(dtype=np.float64)
    known_rows: list[dict[str, Any]] = []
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
                "promoted": bool(prom[ii]),
                "is_generated": False,
                "source": "index",
            }
        )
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
    cond_tag = "B" if is_c3 else "A"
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
        surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]

    raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
    if not raw_novs:
        filt_novs = []
    elif stratum == "Class3B_cluster":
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

    novels: list[dict[str, Any]] = []
    for g in filt_novs:
        f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
        gc = dict(g)
        gc["formula"] = f_val
        gc["formula_rank"] = f_rnk
        gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
        novels.append(gc)

    if novels:
        pkey = (
            "live",
            spec.deep_reach_specialist_dir,
            spec.deep_reach_shift_specialist_dir,
            float(spec.deep_reach_shift_blend_weight),
            bool(spec.reach_exclude_e180_parents),
            ds,
            mode_tag,
            cond_tag,
            mid,
            len(novels),
            round(known_ctx["max_known_sp"], 4),
            round(known_ctx["top1_known_sp"], 4),
            round(known_ctx["rank2_known_sp"], 4),
            round(known_ctx["rank3_known_sp"], 4),
        )
        probs = ctx._prob_cache.get(pkey)
        if probs is None:
            X1 = LIR.extract_pool_features(novels, known_ctx, schema=spec_v1.feature_schema)
            probs = spec_v1.predict_proba(X1)
            if spec_sh is not None:
                Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
                w_sh = float(spec.deep_reach_shift_blend_weight)
                probs = (1.0 - w_sh) * probs + w_sh * spec_sh.predict_proba(Xsh)
            ctx._prob_cache[pkey] = probs
        merged = LIR.admit_specialist_candidates(known_rows, novels, probs, policy, top_k=BAC.CUT)
    else:
        probs = np.zeros(0, dtype=np.float64)
        merged = list(known_rows)

    final_keys = [str(r["key"]) for r in merged]
    mrr_val = BAC._mrr_at_k(final_keys, tkeys, k=BAC.CUT)

    was_killed_by_fp = False
    if is_c3 and is_promoted and mrr_val == 0.0 and novels:
        unprom_known = [{**r, "promoted": False} for r in known_rows]
        merged_cf = LIR.admit_specialist_candidates(unprom_known, novels, probs, policy, top_k=BAC.CUT)
        if BAC._mrr_at_k([r["key"] for r in merged_cf], tkeys, k=BAC.CUT) > 0.0:
            was_killed_by_fp = True

    return mrr_val, fp_c3, was_killed_by_fp


def prepare_cached_boards(
    ctx: BAC.BoardSimContext,
    boards: Sequence,
    spec: BAC.ProfileSpec,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Stages 1, 2, 4 + T19 signals + baseline Stage 3/5 ONCE across all boards."""
    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir) if (spec.deep_reach and spec.deep_reach_specialist_dir) else None
    spec_sh = (
        ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
        if (spec.deep_reach and spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0)
        else None
    )
    policy = spec.build_admission_policy() if spec.deep_reach else None

    cached_boards: list[dict[str, Any]] = []
    all_mrr: list[np.ndarray] = []
    all_strata: list[str] = []
    all_mols: list[str] = []
    all_clusters: list[str] = []
    total_fp_kills = 0
    total_fp_c3 = 0

    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        mol_pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).tolist()
        cluster_ids = [str(ctx.mol_info[mp].get("cluster_id", f"{mp[0]}:{mp[1]}")) for mp in mol_pairs]

        dfs, exclusions, lib_list, cut_list = [], [], [], []
        for (ds, mid), stratum in zip(mol_pairs, strata_arr):
            df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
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

        cfg_bdn = BDN.RECOMMENDED_CONFIG
        spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
        pairs = BDN.compute_batch_pairs(
            spectra_list,
            sim_mode=cfg_bdn.sim_mode,
            min_matched=cfg_bdn.min_matched,
            window_da=cfg_bdn.window_da,
        )
        precomp = {"__all__": pairs}
        mol_id_strs = [f"{d}:{m}" for d, m in mol_pairs]
        if spec.batch_delta_net and total_rows > 0 and n_mol >= 2:
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr,
                n_mol=n_mol,
                mol_ids=mol_id_strs,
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
                precomputed_batch_pairs=precomp,
            )

        # Compute T19 signals strictly within this 400-molecule board
        gap = BDN.compute_noncongener_lib_gap(
            mol_arr, n_mol, keys_arr, smiles_arr, lib_arr, cut_arr,
            marginal_upper=0.85, congener_tanimoto=0.60,
        )
        corrob_any = BDN.compute_batch_lib_corroboration(
            mol_arr, n_mol, mol_id_strs, tot_arr, frank_arr, keys_arr, smiles_arr, spectra_list,
            lib_sim=lib_arr, lib_cut=cut_arr, batch_ids=None,
            marginal_upper=0.85, min_sim=0.50, sim_mode="modcos", corrob_tanimoto=0.55,
            require_anchor=False, precomputed_batch_pairs=precomp,
        )
        corrob_anchor = BDN.compute_batch_lib_corroboration(
            mol_arr, n_mol, mol_id_strs, tot_arr, frank_arr, keys_arr, smiles_arr, spectra_list,
            lib_sim=lib_arr, lib_cut=cut_arr, batch_ids=None,
            marginal_upper=0.85, min_sim=0.50, sim_mode="modcos", corrob_tanimoto=0.55,
            require_anchor=True, precomputed_batch_pairs=precomp,
        )

        # Baseline per-molecule scoring
        mrr_b = np.zeros(n_mol, dtype=np.float64)
        fp_c3_b = np.zeros(n_mol, dtype=bool)
        fp_kill_b = np.zeros(n_mol, dtype=bool)
        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            if en <= st:
                continue
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom = rank_score.order(mol0, np.nan_to_num(tot_arr[st:en], nan=-1e9), frank_arr[st:en], lib_arr[st:en], cut_arr[st:en])
            mv, fpc, fpk = _score_one_mol(
                ctx, spec, spec_v1, spec_sh, policy, ds, mid, stratum,
                dfs[i], exclusions[i], tot_arr[st:en], frank_arr[st:en], lib_arr[st:en], cut_arr[st:en], perm, prom,
            )
            mrr_b[i] = mv
            fp_c3_b[i] = fpc
            fp_kill_b[i] = fpk

        cached_boards.append(
            {
                "n_mol": n_mol,
                "mol_pairs": mol_pairs,
                "strata_arr": strata_arr,
                "cluster_ids": cluster_ids,
                "dfs": dfs,
                "exclusions": exclusions,
                "offsets": offsets,
                "tot_arr": tot_arr,
                "frank_arr": frank_arr,
                "lib_arr": lib_arr,
                "cut_arr": cut_arr,
                "gap": gap,
                "corrob_any": corrob_any,
                "corrob_anchor": corrob_anchor,
                "base_mrr": mrr_b,
                "base_fp_c3": fp_c3_b,
                "base_fp_kill": fp_kill_b,
            }
        )
        all_mrr.append(mrr_b)
        all_strata.extend(strata_arr)
        all_mols.extend(mol_id_strs)
        all_clusters.extend(cluster_ids)
        total_fp_c3 += int(fp_c3_b.sum())
        total_fp_kills += int(fp_kill_b.sum())

    mrr_flat = np.concatenate(all_mrr)
    strata_flat = np.asarray(all_strata, dtype=object)
    per_stratum = {st: float(np.mean(mrr_flat[strata_flat == st])) for st in BAC.STRATA}
    base_res = {
        "profile": spec.name,
        "mean_mrr": float(np.mean(mrr_flat)),
        "per_stratum": per_stratum,
        "false_promo_class3": total_fp_c3,
        "false_promo_reach_kills": total_fp_kills,
        "tier1_overrides_2b": 0,
        "tier1_harms_2b": 0,
        "n_boards": len(boards),
        "n_obs": int(len(mrr_flat)),
        "n_unique_clusters": int(len(set(all_clusters))),
        "_mrr_flat": mrr_flat,
        "_strata_flat": strata_flat,
        "_mols_flat": all_mols,
        "_clusters_flat": all_clusters,
    }
    return cached_boards, base_res


def eval_t19_variant(
    ctx: BAC.BoardSimContext,
    cached_boards: Sequence[Mapping[str, Any]],
    spec: BAC.ProfileSpec,
    *,
    guard_mode: str,
    tau_gap: float,
    corrob_mode: str,
) -> tuple[dict[str, Any], dict[str, int]]:
    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir) if (spec.deep_reach and spec.deep_reach_specialist_dir) else None
    spec_sh = (
        ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
        if (spec.deep_reach and spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0)
        else None
    )
    policy = spec.build_admission_policy() if spec.deep_reach else None

    all_mrr: list[np.ndarray] = []
    all_strata: list[str] = []
    all_mols: list[str] = []
    all_clusters: list[str] = []
    total_fp_c3 = 0
    total_fp_kills = 0
    n_dem_rows = 0
    n_dem_mols = 0
    n_marg_rows = 0
    n_corrob_rows = 0

    for cb in cached_boards:
        n_mol = cb["n_mol"]
        offsets = cb["offsets"]
        tot_arr = cb["tot_arr"]
        frank_arr = cb["frank_arr"]
        lib_arr = cb["lib_arr"]
        cut_arr = cb["cut_arr"]
        gap = cb["gap"]
        corrob = (
            np.zeros(len(gap), dtype=bool)
            if corrob_mode == "no_corrob"
            else cb["corrob_any"]
            if corrob_mode == "bdn_any"
            else cb["corrob_anchor"]
        )
        marg = np.isfinite(lib_arr) & (lib_arr >= cut_arr) & (lib_arr < 0.85)
        n_marg_rows += int(marg.sum())
        n_corrob_rows += int((marg & corrob).sum())

        mrr_v = cb["base_mrr"].copy()
        fp_c3_v = cb["base_fp_c3"].copy()
        fp_kill_v = cb["base_fp_kill"].copy()

        for i, ((ds, mid), stratum) in enumerate(zip(cb["mol_pairs"], cb["strata_arr"])):
            st, en = int(offsets[i]), int(offsets[i + 1])
            if en <= st:
                continue
            g_m = gap[st:en]
            c_m = corrob[st:en]
            l_m = lib_arr[st:en]
            cu_m = cut_arr[st:en]
            # Fast check: does any row in this molecule get demoted?
            dem_fast = np.isfinite(l_m) & (l_m >= cu_m) & (l_m < 0.85) & np.isfinite(g_m) & (g_m < tau_gap) & (~c_m)
            if not dem_fast.any():
                continue
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom, dem = BDN.order_with_noncongener_lib_guard(
                mol0, 1, tot_arr[st:en], frank_arr[st:en], l_m, cu_m,
                lib_gap_noncongener=g_m, bdn_lib_corrob=c_m,
                mode=guard_mode, marginal_upper=0.85, tau_gap=tau_gap,
            )
            n_dem_rows += int(dem.sum())
            n_dem_mols += 1
            mv, fpc, fpk = _score_one_mol(
                ctx, spec, spec_v1, spec_sh, policy, ds, mid, stratum,
                cb["dfs"][i], cb["exclusions"][i], tot_arr[st:en], frank_arr[st:en], l_m, cu_m, perm, prom,
            )
            mrr_v[i] = mv
            fp_c3_v[i] = fpc
            fp_kill_v[i] = fpk

        all_mrr.append(mrr_v)
        all_strata.extend(cb["strata_arr"])
        all_mols.extend([f"{d}:{m}" for d, m in cb["mol_pairs"]])
        all_clusters.extend(cb["cluster_ids"])
        total_fp_c3 += int(fp_c3_v.sum())
        total_fp_kills += int(fp_kill_v.sum())

    mrr_flat = np.concatenate(all_mrr)
    strata_flat = np.asarray(all_strata, dtype=object)
    per_stratum = {st: float(np.mean(mrr_flat[strata_flat == st])) for st in BAC.STRATA}
    res = {
        "profile": f"{spec.name}__{guard_mode}__tau{tau_gap:.2f}__{corrob_mode}",
        "mean_mrr": float(np.mean(mrr_flat)),
        "per_stratum": per_stratum,
        "false_promo_class3": total_fp_c3,
        "false_promo_reach_kills": total_fp_kills,
        "tier1_overrides_2b": 0,
        "tier1_harms_2b": 0,
        "n_boards": len(cached_boards),
        "n_obs": int(len(mrr_flat)),
        "n_unique_clusters": int(len(set(all_clusters))),
        "_mrr_flat": mrr_flat,
        "_strata_flat": strata_flat,
        "_mols_flat": all_mols,
        "_clusters_flat": all_clusters,
    }
    stats = {
        "n_marg_rows": n_marg_rows,
        "n_corrob_rows": n_corrob_rows,
        "n_demoted_rows": n_dem_rows,
        "n_demoted_mols": n_dem_mols,
    }
    return res, stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fast exact T19 boardsim_ac evaluation")
    parser.add_argument("--split", choices=BAD.VALID_SPLITS, default="dev_2_3")
    parser.add_argument("--sealed-confirm-locked", action="store_true")
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--n-boards", type=int, default=BAC.DEFAULT_N_BOARDS)
    parser.add_argument("--board-size", type=int, default=BAC.DEFAULT_BOARD_SIZE)
    parser.add_argument("--seed", type=int, default=BAC.BASE_SEED)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--only-cell", default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    t0 = time.time()
    BAD.validate_split_lock(args.split, sealed_confirm_locked=bool(args.sealed_confirm_locked))

    spec = BAC.profile_spec_from_json(args.profile)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(
        manifest_full, split=args.split, sealed_confirm_locked=bool(args.sealed_confirm_locked)
    )
    boards = BAC.sample_virtual_boards(
        manifest_df, n_boards=args.n_boards, board_size=args.board_size, base_seed=args.seed
    )
    ctx = BAC.BoardSimContext(manifest_df, tau_cluster=BAD.DEFAULT_TAU_CLUSTER)

    print(f"Preparing {args.n_boards}x{args.board_size} boards ({args.split}, {spec.name})...", flush=True)
    cached_boards, base_res = prepare_cached_boards(ctx, boards, spec)
    print(
        f"Baseline ready in {time.time() - t0:.1f}s: overall={base_res['mean_mrr']:.6f} | "
        f"C1={base_res['per_stratum']['Class1_twins']:.4f} "
        f"C2A={base_res['per_stratum']['Class2A_coconut']:.4f} "
        f"C2B={base_res['per_stratum']['Class2B_unannot']:.4f} "
        f"C3A={base_res['per_stratum']['Class3A_1hop']:.4f} "
        f"C3B={base_res['per_stratum']['Class3B_cluster']:.4f} | "
        f"fp_kills={base_res['false_promo_reach_kills']}",
        flush=True,
    )

    # Exact parity check on board 0 against official boardsim_ac.evaluate_board
    ref_b0 = BAC.evaluate_board(ctx, boards[0], spec)
    b0_diff = float(np.max(np.abs(cached_boards[0]["base_mrr"] - ref_b0["mrr"])))
    assert b0_diff == 0.0, f"Board 0 parity mismatch: {b0_diff}"
    print(f"Board 0 exact parity vs boardsim_ac.evaluate_board: max_abs_diff={b0_diff:.1e} PASS", flush=True)

    cells: list[tuple[str, float, str]] = []
    if args.only_cell:
        parts = args.only_cell.split("__")
        assert len(parts) == 3 and parts[1].startswith("tau")
        cells.append((parts[0], float(parts[1][3:]), parts[2]))
    else:
        for gm in MODES:
            for cm in CORROB_MODES:
                for tg in TAU_GAP_GRID:
                    cells.append((gm, tg, cm))

    results: dict[str, Any] = {}
    hdr = f"{'cell':32s} | {'overall Δ [95% CI]':>26s} | {'C1 Δ':>9s} | {'C2A Δ':>9s} | {'C2B Δ':>9s} | {'C3A Δ':>9s} | {'C3B Δ':>9s} | {'Δfpk':>4s} | {'demM':>4s}"
    print("\n" + hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for gm, tg, cm in cells:
        cid = f"{gm}__tau{tg:.2f}__{cm}"
        cand_res, st = eval_t19_variant(ctx, cached_boards, spec, guard_mode=gm, tau_gap=tg, corrob_mode=cm)
        cmp = BAC.compare_profiles(cand_res, base_res, n_boot=args.n_boot, seed=args.seed)
        ov = cmp["overall"]
        bs = cmp["by_stratum"]
        print(
            f"{cid:32s} | "
            f"{ov['delta']:+.6f} [{ov['ci_lo']:+.5f},{ov['ci_hi']:+.5f}] | "
            f"{bs['Class1_twins']['delta']:+.6f} | "
            f"{bs['Class2A_coconut']['delta']:+.6f} | "
            f"{bs['Class2B_unannot']['delta']:+.6f} | "
            f"{bs['Class3A_1hop']['delta']:+.6f} | "
            f"{bs['Class3B_cluster']['delta']:+.6f} | "
            f"{cmp['delta_false_promo_reach_kills']:+4d} | "
            f"{st['n_demoted_mols']:4d}",
            flush=True,
        )
        results[cid] = {
            "guard_mode": gm,
            "tau_gap": tg,
            "corrob_mode": cm,
            **st,
            "profile": BAC.strip_private_arrays(cand_res),
            "comparison": cmp,
        }

    out_path = args.out_json or (OUT_DIR / f"boardsim_t19_{args.split}.json")
    payload = {
        "experiment": "w14_t19_noncongener_bdn_lib",
        "split": args.split,
        "baseline_profile": spec.name,
        "casmi_files_read": int(getattr(ctx, "casmi_files_read", 0)),
        "board0_parity_max_abs_diff": b0_diff,
        "baseline": BAC.strip_private_arrays(base_res),
        "variants": results,
        "seconds": round(time.time() - t0, 2),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
