"""Wave 14-2 Task Card T16 — Step 1: Mandatory 15-Min 0-CU Kill-Test (AUROC >= 0.70 Gate).

Computes zero-prior 4-family rank consensus on Known Ranks k in {1, 2, 3} across
{ens4, glacier_v2, flare_v2, w13c1_h2} strictly within each molecule's shortlist
(`in_shortlist == True` ONLY, per T05 review):
  - `known_k_max_fam_rank`
  - `known_k_fam_rank_iqr`
  - `gen_beats_known_k_n_fams`

Evaluates exact AUROC separating `Class 2A + 2B` true known hits at Ranks 1-3
from `Class 3A + 3B` decoys on `boardsim_ac --split dev_2_3` (strictly `dev_2_3`,
ZERO `sealed_1_3` reads, ZERO CASMI reads, 0 CU).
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

from pipeline.evaluation import boardsim_ac as BS
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score

RES_DIR = Path(__file__).resolve().parent
PROFILE_NAME = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
FAMILY_COLS: tuple[str, ...] = ("cos_ens4", "glacier_v2", "flare_v2", "w13c1_h2")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _exact_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact Mann-Whitney U AUROC (higher `scores` predicts `y_true == 1`), tie-aware."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    y = y[mask]
    s = s[mask]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    # Average ranks for ties (1-based)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    u_stat = sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / (n_pos * n_neg))


def _shortlist_desc_ranks(vals: np.ndarray) -> np.ndarray:
    """1-based descending average ranks over finite elements of `vals` (strictly within shortlist).

    Non-finite entries receive `np.nan`.
    """
    n = len(vals)
    out = np.full(n, np.nan, dtype=np.float64)
    fin = np.isfinite(vals)
    n_fin = int(fin.sum())
    if n_fin == 0:
        return out
    fin_idx = np.flatnonzero(fin)
    v = vals[fin_idx].astype(np.float64, copy=False)
    order = np.argsort(-v, kind="mergesort")
    v_sorted = v[order]
    ranks = np.empty(n_fin, dtype=np.float64)
    i = 0
    while i < n_fin:
        j = i + 1
        while j < n_fin and v_sorted[j] == v_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    out[fin_idx] = ranks
    return out


def compute_shortlist_4fam_ranks(df_m: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute 1-based descending ranks for each of the 4 neural families strictly over `in_shortlist` rows."""
    n = len(df_m)
    sl_mask = df_m["in_shortlist"].to_numpy(dtype=bool)
    sl_idx = np.flatnonzero(sl_mask)
    ranks_by_fam: dict[str, np.ndarray] = {}
    for col in FAMILY_COLS:
        full_r = np.full(n, np.nan, dtype=np.float64)
        if col in df_m.columns and len(sl_idx) > 0:
            v_sl = df_m[col].to_numpy(dtype=np.float64)[sl_idx]
            full_r[sl_idx] = _shortlist_desc_ranks(v_sl)
        ranks_by_fam[col] = full_r
    return ranks_by_fam


def main() -> int:
    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    spec = BS.profile_spec_from_json(PROFILE_NAME)

    _log("Loading dev_2_3 manifest and sampling 20 x 400 virtual boards...")
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BS.sample_virtual_boards(
        manifest_df,
        n_boards=BS.DEFAULT_N_BOARDS,
        board_size=BS.DEFAULT_BOARD_SIZE,
        base_seed=BS.BASE_SEED,
    )
    ctx = BS.BoardSimContext(manifest_df, tau_cluster=BAD.DEFAULT_TAU_CLUSTER, log=_log)
    assert ctx.casmi_files_read == 0, f"CASMI lock violated: {ctx.casmi_files_read}"

    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir)
    spec_sh = (
        ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
        if (spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0)
        else None
    )

    records: list[dict[str, Any]] = []
    bdn_pairs: dict[str, Any] = {}

    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        mol_pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).tolist()

        dfs: list[pd.DataFrame] = []
        exclusions: list[set[str]] = []
        lib_list: list[np.ndarray] = []
        cut_list: list[np.ndarray] = []

        for (ds, mid), stratum in zip(mol_pairs, strata_arr):
            df_m, excl = BS._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
            dfs.append(df_m)
            exclusions.append(excl)
            is_twins = stratum == "Class1_twins"
            is_light = ctx.mol_info[(ds, mid)]["is_light_le348"]
            lib_m, cut_m = BS._library_scores_and_cutoff(df_m, spec, is_twins=is_twins, is_light_le348=is_light)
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
            bkey = f"board_{b_idx}"
            if bkey not in bdn_pairs:
                bdn_pairs[bkey] = BDN.compute_batch_pairs(
                    spectra_list,
                    sim_mode=cfg_bdn.sim_mode,
                    min_matched=cfg_bdn.min_matched,
                    window_da=cfg_bdn.window_da,
                )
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
                precomputed_batch_pairs={"__all__": bdn_pairs[bkey]},
            )

        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            if stratum not in ("Class2A_coconut", "Class2B_unannot", "Class3A_1hop", "Class3B_cluster"):
                continue
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            if en <= st or df_m.empty:
                continue
            info = ctx.mol_info[(ds, mid)]
            tkeys = info["truth_keys"]
            is_c3 = stratum in BS.CLASS3_STRATA

            tot_m = tot_arr[st:en]
            frank_m = frank_arr[st:en]
            lib_m = lib_arr[st:en]
            cut_m = cut_arr[st:en]
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
            is_promoted = bool(prom.any())

            # Compute 4-family shortlist ranks strictly within `in_shortlist`
            fam_ranks = compute_shortlist_4fam_ranks(df_m)
            n_sl = int(df_m["in_shortlist"].sum())

            # Prepare top generated candidate (same as evaluate_board)
            top_perm = perm[: BS.CUT]
            sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
            f_m = df_m["formula"].to_numpy(dtype=np.float64)
            fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
            fk_to_f: dict[int, tuple[float, int]] = {}
            for idx in top_perm:
                ii = int(idx)
                fki = int(fk_m[ii])
                if fki not in fk_to_f:
                    fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
            default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)

            k_sp_vals = [float(sp_f_m[int(idx)]) for idx in top_perm if math.isfinite(float(sp_f_m[int(idx)]))]
            k_f2_vals = [float(df_m["flare_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))]
            k_g2_vals = [float(df_m["glacier_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))]
            known_ctx = {
                "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                "top1_known_sp": float(sp_f_m[int(top_perm[0])]) if len(top_perm) else 0.0,
                "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                **LIR.known_rank_context(k_sp_vals),
            }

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
                surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]

            raw_novs = ctx.reach_novels.get((ds, f"noref_{cond_tag}", mid), ())
            if raw_novs:
                if stratum == "Class3B_cluster":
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

            top_gen: dict[str, Any] | None = None
            top_gen_prob = float("nan")
            if filt_novs:
                novels: list[dict[str, Any]] = []
                for g in filt_novs:
                    f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    gc = dict(g)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                    novels.append(gc)
                X1 = LIR.extract_pool_features(novels, known_ctx, schema=spec_v1.feature_schema)
                pr = spec_v1.predict_proba(X1)
                if spec_sh is not None:
                    Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
                    w_sh = float(spec.deep_reach_shift_blend_weight)
                    pr = (1.0 - w_sh) * pr + w_sh * spec_sh.predict_proba(Xsh)
                best_gi = int(np.argmax(pr))
                top_gen = novels[best_gi]
                top_gen_prob = float(pr[best_gi])

            # Record Known Ranks k in {1, 2, 3}
            for k in (1, 2, 3):
                if k > len(perm):
                    continue
                ii = int(perm[k - 1])
                k_key = str(df_m["key"].iat[ii])
                is_hit = (not is_c3) and (k_key in tkeys)
                in_sl = bool(df_m["in_shortlist"].iat[ii])

                r_list = [float(fam_ranks[col][ii]) for col in FAMILY_COLS if math.isfinite(float(fam_ranks[col][ii]))]
                n_fams = len(r_list)
                if n_fams > 0:
                    max_fam_rank = float(max(r_list))
                    mean_fam_rank = float(np.mean(r_list))
                    med_fam_rank = float(np.median(r_list))
                    iqr_fam_rank = float(np.percentile(r_list, 75) - np.percentile(r_list, 25))
                else:
                    max_fam_rank = float("nan")
                    mean_fam_rank = float("nan")
                    med_fam_rank = float("nan")
                    iqr_fam_rank = float("nan")

                # Compare top_gen vs known_k across available neural families:
                # {ens4 (ranker_z vs cos_ens4), glacier_v2, flare_v2, (w13c1_h2 if present on gen)}
                if top_gen is not None:
                    beats = 0
                    avail = 0
                    for g_col, k_col in (("ranker_z", "cos_ens4"), ("glacier_v2", "glacier_v2"), ("flare_v2", "flare_v2"), ("w13c1_h2", "w13c1_h2")):
                        gv = float(top_gen.get(g_col, np.nan))
                        kv = float(df_m[k_col].iat[ii]) if k_col in df_m.columns else float("nan")
                        if math.isfinite(gv) and math.isfinite(kv):
                            avail += 1
                            if gv > kv:
                                beats += 1
                    gen_beats_n = float(beats) if avail > 0 else float("nan")
                    gen_sp_margin = float(top_gen["sp_plus_f"]) - float(sp_f_m[ii])
                else:
                    gen_beats_n = float("nan")
                    gen_sp_margin = float("nan")

                records.append(
                    {
                        "board_id": b_idx,
                        "dataset": ds,
                        "molecule_id": mid,
                        "stratum": stratum,
                        "is_c3": is_c3,
                        "is_promoted": is_promoted,
                        "k": k,
                        "is_hit": is_hit,
                        "in_sl": in_sl,
                        "n_sl": n_sl,
                        "n_fams": n_fams,
                        "r_ens4": float(fam_ranks["cos_ens4"][ii]),
                        "r_glacier_v2": float(fam_ranks["glacier_v2"][ii]),
                        "r_flare_v2": float(fam_ranks["flare_v2"][ii]),
                        "r_w13c1_h2": float(fam_ranks["w13c1_h2"][ii]),
                        "known_k_max_fam_rank": max_fam_rank,
                        "known_k_mean_fam_rank": mean_fam_rank,
                        "known_k_med_fam_rank": med_fam_rank,
                        "known_k_fam_rank_iqr": iqr_fam_rank,
                        "gen_beats_known_k_n_fams": gen_beats_n,
                        "has_gen": top_gen is not None,
                        "top_gen_prob": top_gen_prob,
                        "gen_sp_margin": gen_sp_margin,
                    }
                )

    rdf = pd.DataFrame(records)
    _log(f"Collected {len(rdf):,} (board, mol, k) rows in {time.time() - t0:.1f}s")

    # Filter to Class 2A+2B true known hits (y=1) vs Class 3A+3B decoys (y=0)
    eval_df = rdf[(rdf["is_hit"] == True) | (rdf["is_c3"] == True)].copy()  # noqa: E712
    eval_df["y"] = eval_df["is_hit"].astype(np.int64)

    # Also unique (dataset, molecule_id, stratum, k) deduplicated view
    eval_uniq = eval_df.drop_duplicates(subset=["dataset", "molecule_id", "stratum", "k"]).copy()

    # For AUROC, higher score -> more likely y=1 (true known hit):
    # Smaller max_fam_rank, smaller iqr, smaller gen_beats_n -> more likely true known hit => negate!
    feat_specs = [
        ("known_k_max_fam_rank", -1.0),
        ("known_k_fam_rank_iqr", -1.0),
        ("gen_beats_known_k_n_fams", -1.0),
        ("known_k_mean_fam_rank", -1.0),
        ("known_k_med_fam_rank", -1.0),
        ("r_ens4", -1.0),
        ("r_glacier_v2", -1.0),
        ("r_flare_v2", -1.0),
        ("r_w13c1_h2", -1.0),
    ]

    def _summarize_subset(sub: pd.DataFrame) -> dict[str, Any]:
        y = sub["y"].to_numpy(dtype=np.int64)
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        aurocs: dict[str, float | None] = {}
        for fname, sign in feat_specs:
            aurocs[fname] = _exact_auroc(y, sign * sub[fname].to_numpy(dtype=np.float64))
        return {"n_pos_hits": n_pos, "n_neg_c3_decoys": n_neg, "auroc": aurocs}

    subsets = {
        "all_board_episodes_k123": eval_df,
        "all_board_episodes_k1": eval_df[eval_df["k"] == 1],
        "all_board_episodes_k2": eval_df[eval_df["k"] == 2],
        "all_board_episodes_k3": eval_df[eval_df["k"] == 3],
        "unpromoted_k123": eval_df[~eval_df["is_promoted"]],
        "unpromoted_k1": eval_df[(~eval_df["is_promoted"]) & (eval_df["k"] == 1)],
        "unpromoted_k2": eval_df[(~eval_df["is_promoted"]) & (eval_df["k"] == 2)],
        "unpromoted_k3": eval_df[(~eval_df["is_promoted"]) & (eval_df["k"] == 3)],
        "unpromoted_with_gen_k123": eval_df[(~eval_df["is_promoted"]) & (eval_df["has_gen"])],
        "unpromoted_with_gen_k1": eval_df[(~eval_df["is_promoted"]) & (eval_df["has_gen"]) & (eval_df["k"] == 1)],
        "unpromoted_with_gen_k2": eval_df[(~eval_df["is_promoted"]) & (eval_df["has_gen"]) & (eval_df["k"] == 2)],
        "unpromoted_with_gen_k3": eval_df[(~eval_df["is_promoted"]) & (eval_df["has_gen"]) & (eval_df["k"] == 3)],
        "c2b_only_vs_c3_k123": eval_df[(eval_df["stratum"] == "Class2B_unannot") | (eval_df["is_c3"])],
        "c2b_only_vs_c3_k1": eval_df[((eval_df["stratum"] == "Class2B_unannot") | (eval_df["is_c3"])) & (eval_df["k"] == 1)],
        "c2b_only_vs_c3_k23": eval_df[((eval_df["stratum"] == "Class2B_unannot") | (eval_df["is_c3"])) & (eval_df["k"].isin([2, 3]))],
        "unique_mols_k123": eval_uniq,
        "unique_mols_k1": eval_uniq[eval_uniq["k"] == 1],
        "unique_mols_k2": eval_uniq[eval_uniq["k"] == 2],
        "unique_mols_k3": eval_uniq[eval_uniq["k"] == 3],
    }

    results: dict[str, Any] = {
        "schema_version": "w14_t16_killtest/v1",
        "split": "dev_2_3",
        "profile": PROFILE_NAME,
        "casmi_files_read": int(ctx.casmi_files_read),
        "elapsed_sec": round(time.time() - t0, 2),
        "n_rows_total": int(len(rdf)),
        "in_shortlist_frac": float(rdf["in_sl"].mean()) if len(rdf) else 0.0,
        "n_fams_counts": {str(k): int(v) for k, v in rdf["n_fams"].value_counts().sort_index().items()},
        "subsets": {name: _summarize_subset(sub) for name, sub in subsets.items()},
    }

    # Check kill-test gate (primary: all_board_episodes_k123 and unique_mols_k123 max AUROC across the 3 core features)
    core_feats = ("known_k_max_fam_rank", "known_k_fam_rank_iqr", "gen_beats_known_k_n_fams")
    best_all = max(
        (results["subsets"]["all_board_episodes_k123"]["auroc"][f] or 0.0) for f in core_feats
    )
    best_uniq = max(
        (results["subsets"]["unique_mols_k123"]["auroc"][f] or 0.0) for f in core_feats
    )
    best_k1 = max(
        (results["subsets"]["all_board_episodes_k1"]["auroc"][f] or 0.0) for f in core_feats
    )
    results["kill_test_gate"] = {
        "threshold": 0.70,
        "best_core_auroc_all_k123": best_all,
        "best_core_auroc_unique_k123": best_uniq,
        "best_core_auroc_all_k1": best_k1,
        "pass_all_k123": bool(best_all >= 0.70),
        "pass_unique_k123": bool(best_uniq >= 0.70),
    }

    out_path = RES_DIR / "step1_killtest_auroc.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path}")
    print(json.dumps(results["kill_test_gate"], indent=2))
    for sname in (
        "all_board_episodes_k123",
        "all_board_episodes_k1",
        "all_board_episodes_k2",
        "all_board_episodes_k3",
        "unpromoted_with_gen_k123",
        "c2b_only_vs_c3_k123",
        "unique_mols_k123",
    ):
        s = results["subsets"][sname]
        a = s["auroc"]
        print(
            f"{sname:28s} pos={s['n_pos_hits']:4d} neg={s['n_neg_c3_decoys']:4d} | "
            f"max_r={a['known_k_max_fam_rank']:.4f} iqr={a['known_k_fam_rank_iqr']:.4f} "
            f"gen_beats={a['gen_beats_known_k_n_fams'] if a['gen_beats_known_k_n_fams'] is not None else float('nan'):.4f} | "
            f"ens4={a['r_ens4']:.4f} gl2={a['r_glacier_v2']:.4f} fl2={a['r_flare_v2']:.4f} w13={a['r_w13c1_h2']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
