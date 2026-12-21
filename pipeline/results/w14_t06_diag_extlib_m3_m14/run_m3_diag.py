"""Wave 14 Task T06 — Measurement M3: Class 1 10% Loss Split & #74 / E07 Kill-Test.

Runs full coupled `boardsim_ac` (20 x 400 unseen real Bruker timsTOF molecules) for
`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb` (0 CU, zero CASMI reads) and computes:
  1. Exact decomposition of Class 1 (`Class1_twins`, ~0.8984) loss (1 - MRR) into:
     - `not_promoted` -> `[0.60, eff_cut)` (sub-split by current rank 1, 2, >=3) and `< 0.60` (and absent)
     - `wrongly_promoted` (promoted set contains no truth key)
     - `promoted_wrong_order` (truth key is promoted, but another promoted candidate beat it)
  2. Exact counterfactual `#74` Place-2 floor (`[0.60, eff_cut)` on `!promoted` molecules):
     - Class 1 gain (exact MRR units and molecule counts, place >= 3 -> place 2)
     - Class 2 + Class 3 cost (answers at place 2, places 2-3, and places 2-25 displaced by a false `[0.60, eff_cut)` match)
     - Round 6 `#74` kill gate: `T17` pure floor drops if `gain < 2 * cost`.
  3. Exact counterfactual `E07` neural-corroborated Place-2 floor (`[0.58, eff_cut)` with
     zero-prior neural rank `<= 5` and `<= 10`, reported for both `sp_plus_f` = neural+formula
     and `sp_all` = pure neural without formula):
     - Class 1 gain vs Class 2 + Class 3 cost in exact MRR units and molecule counts.

Usage:
    nice -n 10 .venv/bin/python -I pipeline/results/w14_t06_diag_extlib_m3_m14/run_m3_diag.py
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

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
PROFILE_NAME = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"


def _rank_of_truth(keys: list[str], tkeys: set[str]) -> int | None:
    """Return 1-based rank of first truth key in `keys`, or None if absent."""
    for idx, k in enumerate(keys, start=1):
        if k in tkeys:
            return idx
    return None


def _mrr_from_rank(r: int | None, k: int = BAC.CUT) -> float:
    if r is None or r > k:
        return 0.0
    return 1.0 / float(r)


def _apply_place2_floor(
    final_keys: list[str],
    floor_key: str | None,
    k: int = BAC.CUT,
) -> list[str]:
    """Ensure `floor_key` sits at Place 1 or Place 2 (never overriding Place 1)."""
    if not floor_key or not final_keys:
        return list(final_keys[:k])
    if final_keys[0] == floor_key:
        return list(final_keys[:k])
    if len(final_keys) >= 2 and final_keys[1] == floor_key:
        return list(final_keys[:k])
    # Remove any later occurrence of floor_key and insert at index 1 (Place 2)
    rest = [x for x in final_keys[1:] if x != floor_key]
    out = [final_keys[0], floor_key] + rest
    return out[:k]


def run_diagnostic() -> dict[str, Any]:
    t0 = time.time()
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest(cache_dir=BAC.DEFAULT_CACHE_DIR)
    BAD.assert_no_casmi(manifest_df["dataset"].unique().tolist())

    boards = BAC.sample_virtual_boards(
        manifest_df,
        n_boards=BAC.DEFAULT_N_BOARDS,
        board_size=BAC.DEFAULT_BOARD_SIZE,
        base_seed=BAC.BASE_SEED,
    )
    ctx = BAC.BoardSimContext(manifest_df, cache_dir=BAC.DEFAULT_CACHE_DIR, log=print)
    spec = BAC.profile_spec_from_json(PROFILE_NAME)
    print(f"[m3] Loaded profile {spec.name} (unsupported_knobs={spec.unsupported_knobs})")

    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir) if (spec.deep_reach and spec.deep_reach_specialist_dir) else None
    spec_sh = (
        ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
        if (spec.deep_reach and spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0)
        else None
    )
    policy = spec.build_admission_policy() if spec.deep_reach else None

    # Variants to evaluate counterfactually on every board molecule
    # Each variant: (name, low_cut, neural_col_or_None, max_neural_rank_or_None)
    VARIANTS: list[tuple[str, float, str | None, int | None]] = [
        ("p74_pure_060", 0.60, None, None),
        ("e07_058_sp_plus_f_r5", 0.58, "sp_plus_f", 5),
        ("e07_058_sp_plus_f_r10", 0.58, "sp_plus_f", 10),
        ("e07_058_sp_all_r5", 0.58, "sp_all", 5),
        ("e07_058_sp_all_r10", 0.58, "sp_all", 10),
        ("e07_060_sp_plus_f_r5", 0.60, "sp_plus_f", 5),
        ("e07_060_sp_plus_f_r10", 0.60, "sp_plus_f", 10),
    ]

    all_base_mrr: list[float] = []
    all_strata: list[str] = []
    all_mol_keys: list[str] = []
    variant_mrr: dict[str, list[float]] = {v[0]: [] for v in VARIANTS}

    # Detailed Class 1 loss split counters (summed over all 20 boards * 80 = 1,600 Class 1 evals)
    c1_total = 0
    c1_mrr_sum = 0.0
    c1_loss_sum = 0.0
    c1_buckets: dict[str, dict[str, Any]] = {}

    def _add_c1(bucket: str, loss_val: float, mrr_val: float, mol_key: str) -> None:
        rec = c1_buckets.setdefault(
            bucket,
            {"n_evals": 0, "mrr_sum": 0.0, "loss_sum": 0.0, "unique_mols": set()},
        )
        rec["n_evals"] += 1
        rec["mrr_sum"] += mrr_val
        rec["loss_sum"] += loss_val
        rec["unique_mols"].add(mol_key)

    # Detailed gain / cost counters per variant
    v_stats: dict[str, dict[str, Any]] = {}
    for vname, _, _, _ in VARIANTS:
        v_stats[vname] = {
            "c1_gain_evals": 0,
            "c1_gain_mrr_sum": 0.0,
            "c1_gain_unique_mols": set(),
            "c1_cost_evals": 0,
            "c1_cost_mrr_sum": 0.0,
            "c1_cost_unique_mols": set(),
            "c23_triggered_evals": 0,
            "c23_displaced_place2_evals": 0,
            "c23_displaced_place2_mrr_cost": 0.0,
            "c23_displaced_place2_unique_mols": set(),
            "c23_displaced_place23_evals": 0,
            "c23_displaced_place23_mrr_cost": 0.0,
            "c23_displaced_place23_unique_mols": set(),
            "c23_displaced_all_evals": 0,
            "c23_displaced_all_mrr_cost": 0.0,
            "c23_displaced_all_unique_mols": set(),
            "c23_accidental_gain_evals": 0,
            "c23_accidental_gain_mrr_sum": 0.0,
            "by_stratum_delta_sum": {s: 0.0 for s in BAC.STRATA},
            "by_stratum_gain_sum": {s: 0.0 for s in BAC.STRATA},
            "by_stratum_cost_sum": {s: 0.0 for s in BAC.STRATA},
            "by_stratum_n": {s: 0 for s in BAC.STRATA},
        }

    # Extra Class 1 band diagnostics: count answers in [0.60, cut) and [0.58, cut) by rank
    c1_band_counts = {
        "in_060_cut_not_promoted_total": 0,
        "in_060_cut_not_promoted_rank1": 0,
        "in_060_cut_not_promoted_rank2": 0,
        "in_060_cut_not_promoted_rank_ge3": 0,
        "in_060_cut_not_promoted_rank_ge3_best_in_band_is_ans": 0,
        "in_060_cut_not_promoted_rank_ge3_best_in_band_is_false": 0,
        "in_058_cut_not_promoted_total": 0,
        "in_058_cut_not_promoted_rank_ge3": 0,
        "in_058_cut_not_promoted_rank_ge3_sp_plus_f_le5": 0,
        "in_058_cut_not_promoted_rank_ge3_sp_plus_f_le10": 0,
        "in_058_cut_not_promoted_rank_ge3_sp_all_le5": 0,
        "in_058_cut_not_promoted_rank_ge3_sp_all_le10": 0,
    }

    for b_idx, board_df in enumerate(boards):
        n_mol = len(board_df)
        mol_pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata_arr = board_df["stratum"].astype(str).tolist()

        # Stages 1 & 2
        dfs = []
        exclusions = []
        lib_list = []
        cut_list = []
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

        # Stage 4: BDN
        if spec.batch_delta_net and total_rows > 0 and n_mol >= 2:
            cfg_bdn = BDN.RECOMMENDED_CONFIG
            spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
            pairs = BDN.compute_batch_pairs(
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
                precomputed_batch_pairs={"__all__": pairs},
            )

        # Stage 3 & Stage 5 per molecule
        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            info = ctx.mol_info[(ds, mid)]
            tkeys = info["truth_keys"]
            mkey = f"{ds}:{mid}"

            if en <= st:
                all_base_mrr.append(0.0)
                all_strata.append(stratum)
                all_mol_keys.append(mkey)
                for vname, _, _, _ in VARIANTS:
                    variant_mrr[vname].append(0.0)
                    v_stats[vname]["by_stratum_n"][stratum] += 1
                if stratum == "Class1_twins":
                    c1_total += 1
                    c1_loss_sum += 1.0
                    _add_c1("not_promoted__absent_or_empty_pool", 1.0, 0.0, mkey)
                continue

            tot_m = tot_arr[st:en]
            frank_m = frank_arr[st:en]
            lib_m = lib_arr[st:en]
            cut_m = cut_arr[st:en]
            cand_keys_m = df_m["key"].astype(str).to_numpy()
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
            is_promoted = bool(prom.any())

            top_perm = perm[: BAC.CUT]
            sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
            sp_all_m = df_m["sp_all"].to_numpy(dtype=np.float64)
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
                        "key": str(cand_keys_m[ii]),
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

            # Stage 5 (Track 2 deep_reach)
            final_keys = [r["key"] for r in known_rows]
            if spec.deep_reach and spec_v1 is not None and policy is not None:
                mode_tag = "twins" if stratum == "Class1_twins" else "noref"
                cond_tag = "B" if stratum in ("Class3A_1hop", "Class3B_cluster") else "A"
                raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
                if raw_novs:
                    parent_excl = set(exclusions[i])
                    if spec.reach_exclude_e180_parents:
                        parent_excl |= ctx.e180_keys
                    if stratum == "Class3B_cluster":
                        orig_df = ctx.mol_cands[(ds, mid)]
                        orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys)]
                        del_ranks: set[int] = set()
                        if not orig_b.empty:
                            o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                            o_keys = orig_b["key"].astype(str).to_numpy()[o_idx]
                            for rnk_1, ok in enumerate(o_keys[:15], start=1):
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

                if filt_novs:
                    novels = []
                    for g in filt_novs:
                        f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                        gc = dict(g)
                        gc["formula"] = f_val
                        gc["formula_rank"] = f_rnk
                        gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                        novels.append(gc)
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
                    prob_key = (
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
                    probs = ctx._prob_cache.get(prob_key)
                    if probs is None:
                        X1 = LIR.extract_pool_features(novels, known_ctx, schema=spec_v1.feature_schema)
                        probs = spec_v1.predict_proba(X1)
                        if spec_sh is not None:
                            Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
                            w_sh = float(spec.deep_reach_shift_blend_weight)
                            probs = (1.0 - w_sh) * probs + w_sh * spec_sh.predict_proba(Xsh)
                        ctx._prob_cache[prob_key] = probs
                    merged = LIR.admit_specialist_candidates(known_rows, novels, probs, policy, top_k=BAC.CUT)
                    final_keys = [r["key"] for r in merged]

            base_rank = _rank_of_truth(final_keys, tkeys)
            base_mrr = _mrr_from_rank(base_rank, BAC.CUT)
            all_base_mrr.append(base_mrr)
            all_strata.append(stratum)
            all_mol_keys.append(mkey)

            # Compute zero-prior neural ranks among candidate pool for this molecule
            # (1-based: 1 = highest score)
            sp_f_order = np.argsort(-np.nan_to_num(sp_f_m, nan=-1e9), kind="mergesort")
            sp_f_rank = np.empty(len(sp_f_m), dtype=np.int64)
            sp_f_rank[sp_f_order] = np.arange(1, len(sp_f_m) + 1)

            sp_all_order = np.argsort(-np.nan_to_num(sp_all_m, nan=-1e9), kind="mergesort")
            sp_all_rank = np.empty(len(sp_all_m), dtype=np.int64)
            sp_all_rank[sp_all_order] = np.arange(1, len(sp_all_m) + 1)

            # --- 1. Class 1 10% loss decomposition ---
            if stratum == "Class1_twins":
                c1_total += 1
                c1_mrr_sum += base_mrr
                loss_val = 1.0 - base_mrr
                c1_loss_sum += loss_val

                # Identify truth rows in candidate pool
                truth_mask = np.array([k in tkeys for k in cand_keys_m], dtype=bool)
                truth_idx = np.flatnonzero(truth_mask)

                if is_promoted:
                    prom_idx = np.flatnonzero(prom)
                    truth_promoted = bool((prom & truth_mask).any())
                    if base_rank == 1:
                        _add_c1("correct_place1__promoted", 0.0, 1.0, mkey)
                    elif truth_promoted:
                        _add_c1("promoted_wrong_order", loss_val, base_mrr, mkey)
                    else:
                        _add_c1("wrongly_promoted", loss_val, base_mrr, mkey)
                else:
                    # Not promoted
                    if len(truth_idx) == 0:
                        _add_c1("not_promoted__absent_from_pool", loss_val, base_mrr, mkey)
                    else:
                        # Best library score among truth rows
                        t_libs = np.nan_to_num(lib_m[truth_idx], nan=-1.0)
                        best_t_pos = int(np.argmax(t_libs))
                        best_ti = int(truth_idx[best_t_pos])
                        ans_lib = float(t_libs[best_t_pos])
                        ans_cut = float(cut_m[best_ti])
                        ans_spf_r = int(sp_f_rank[best_ti])
                        ans_spa_r = int(sp_all_rank[best_ti])

                        # Band diagnostics (for all not_promoted Class 1 molecules, including rank 1 & 2)
                        if 0.60 <= ans_lib < ans_cut:
                            c1_band_counts["in_060_cut_not_promoted_total"] += 1
                            if base_rank == 1:
                                c1_band_counts["in_060_cut_not_promoted_rank1"] += 1
                            elif base_rank == 2:
                                c1_band_counts["in_060_cut_not_promoted_rank2"] += 1
                            else:
                                c1_band_counts["in_060_cut_not_promoted_rank_ge3"] += 1
                                # Check if best candidate in [0.60, cut) is the answer or a false candidate
                                in_b = np.isfinite(lib_m) & (lib_m >= 0.60) & (lib_m < cut_m)
                                b_idx_arr = np.flatnonzero(in_b)
                                top_b = int(b_idx_arr[int(np.argmax(lib_m[b_idx_arr]))])
                                if cand_keys_m[top_b] in tkeys:
                                    c1_band_counts["in_060_cut_not_promoted_rank_ge3_best_in_band_is_ans"] += 1
                                else:
                                    c1_band_counts["in_060_cut_not_promoted_rank_ge3_best_in_band_is_false"] += 1

                        if 0.58 <= ans_lib < ans_cut:
                            c1_band_counts["in_058_cut_not_promoted_total"] += 1
                            if base_rank is None or base_rank >= 3:
                                c1_band_counts["in_058_cut_not_promoted_rank_ge3"] += 1
                                if ans_spf_r <= 5:
                                    c1_band_counts["in_058_cut_not_promoted_rank_ge3_sp_plus_f_le5"] += 1
                                if ans_spf_r <= 10:
                                    c1_band_counts["in_058_cut_not_promoted_rank_ge3_sp_plus_f_le10"] += 1
                                if ans_spa_r <= 5:
                                    c1_band_counts["in_058_cut_not_promoted_rank_ge3_sp_all_le5"] += 1
                                if ans_spa_r <= 10:
                                    c1_band_counts["in_058_cut_not_promoted_rank_ge3_sp_all_le10"] += 1

                        if base_rank == 1:
                            _add_c1("correct_place1__not_promoted", 0.0, 1.0, mkey)
                        elif 0.60 <= ans_lib < ans_cut:
                            if base_rank == 2:
                                _add_c1("not_promoted__in_060_cut__place2", loss_val, base_mrr, mkey)
                            else:
                                _add_c1("not_promoted__in_060_cut__place_ge3", loss_val, base_mrr, mkey)
                        else:
                            if 0.58 <= ans_lib < 0.60:
                                _add_c1("not_promoted__in_058_060", loss_val, base_mrr, mkey)
                            else:
                                _add_c1("not_promoted__lt_058", loss_val, base_mrr, mkey)

            # --- 2. Counterfactual Place-2 floor evaluation for #74 and E07 ---
            for vname, low_cut, neural_col, max_nrank in VARIANTS:
                vs = v_stats[vname]
                vs["by_stratum_n"][stratum] += 1
                floor_key: str | None = None
                if not is_promoted:
                    elig = np.isfinite(lib_m) & (lib_m >= low_cut) & (lib_m < cut_m)
                    if neural_col == "sp_plus_f" and max_nrank is not None:
                        elig = elig & (sp_f_rank <= max_nrank)
                    elif neural_col == "sp_all" and max_nrank is not None:
                        elig = elig & (sp_all_rank <= max_nrank)
                    elig_idx = np.flatnonzero(elig)
                    if len(elig_idx) > 0:
                        # Pick candidate with highest library similarity (tie-break by base total score)
                        best_pos = int(
                            np.lexsort((-np.nan_to_num(tot_m[elig_idx], nan=-1e9), -lib_m[elig_idx]))[0]
                        )
                        floor_key = str(cand_keys_m[int(elig_idx[best_pos])])

                new_keys = _apply_place2_floor(final_keys, floor_key, k=BAC.CUT)
                new_rank = _rank_of_truth(new_keys, tkeys)
                new_mrr = _mrr_from_rank(new_rank, BAC.CUT)
                delta = new_mrr - base_mrr

                variant_mrr[vname].append(new_mrr)
                vs["by_stratum_delta_sum"][stratum] += delta
                if delta > 0.0:
                    vs["by_stratum_gain_sum"][stratum] += delta
                elif delta < 0.0:
                    vs["by_stratum_cost_sum"][stratum] += -delta

                if stratum == "Class1_twins":
                    if delta > 0.0:
                        vs["c1_gain_evals"] += 1
                        vs["c1_gain_mrr_sum"] += delta
                        vs["c1_gain_unique_mols"].add(mkey)
                    elif delta < 0.0:
                        vs["c1_cost_evals"] += 1
                        vs["c1_cost_mrr_sum"] += -delta
                        vs["c1_cost_unique_mols"].add(mkey)
                else:
                    # Class 2A, 2B, 3A, 3B
                    if floor_key is not None and floor_key not in tkeys:
                        vs["c23_triggered_evals"] += 1
                    if delta < 0.0:
                        cost = -delta
                        vs["c23_displaced_all_evals"] += 1
                        vs["c23_displaced_all_mrr_cost"] += cost
                        vs["c23_displaced_all_unique_mols"].add(mkey)
                        if base_rank == 2:
                            vs["c23_displaced_place2_evals"] += 1
                            vs["c23_displaced_place2_mrr_cost"] += cost
                            vs["c23_displaced_place2_unique_mols"].add(mkey)
                        if base_rank in (2, 3):
                            vs["c23_displaced_place23_evals"] += 1
                            vs["c23_displaced_place23_mrr_cost"] += cost
                            vs["c23_displaced_place23_unique_mols"].add(mkey)
                    elif delta > 0.0:
                        vs["c23_accidental_gain_evals"] += 1
                        vs["c23_accidental_gain_mrr_sum"] += delta

    # Summarize baseline per-stratum MRR
    base_arr = np.asarray(all_base_mrr, dtype=np.float64)
    strata_np = np.asarray(all_strata, dtype=object)
    total_evals = len(base_arr)
    base_per_stratum = {
        s: float(np.mean(base_arr[strata_np == s])) for s in BAC.STRATA
    }
    base_overall = float(np.mean(base_arr))

    # Format Class 1 split
    c1_split_out: dict[str, Any] = {}
    for bname, rec in sorted(c1_buckets.items()):
        c1_split_out[bname] = {
            "n_evals": int(rec["n_evals"]),
            "share_of_c1_evals": round(rec["n_evals"] / c1_total, 6),
            "n_unique_mols": len(rec["unique_mols"]),
            "loss_mrr_c1": round(rec["loss_sum"] / c1_total, 6),
            "loss_mrr_overall": round(rec["loss_sum"] / total_evals, 6),
            "share_of_c1_loss": round(rec["loss_sum"] / c1_loss_sum, 6) if c1_loss_sum > 0 else 0.0,
        }

    # Combine coarse buckets for readability
    def _sum_buckets(prefixes: tuple[str, ...]) -> dict[str, Any]:
        ne = sum(v["n_evals"] for k, v in c1_buckets.items() if any(k.startswith(p) for p in prefixes))
        ls = sum(v["loss_sum"] for k, v in c1_buckets.items() if any(k.startswith(p) for p in prefixes))
        um = set()
        for k, v in c1_buckets.items():
            if any(k.startswith(p) for p in prefixes):
                um |= v["unique_mols"]
        return {
            "n_evals": int(ne),
            "n_unique_mols": len(um),
            "loss_mrr_c1": round(ls / c1_total, 6),
            "loss_mrr_overall": round(ls / total_evals, 6),
            "share_of_c1_loss": round(ls / c1_loss_sum, 6) if c1_loss_sum > 0 else 0.0,
        }

    c1_coarse = {
        "not_promoted_total_loss": _sum_buckets(("not_promoted__",)),
        "not_promoted_in_060_cut": _sum_buckets(("not_promoted__in_060_cut__",)),
        "not_promoted_lt_060": _sum_buckets(("not_promoted__in_058_060", "not_promoted__lt_058", "not_promoted__absent")),
        "wrongly_promoted": _sum_buckets(("wrongly_promoted",)),
        "promoted_wrong_order": _sum_buckets(("promoted_wrong_order",)),
    }

    # Summarize variants with molecule-cluster paired bootstrap 95% CIs
    variants_out: dict[str, Any] = {}
    for vname, low_cut, neural_col, max_nrank in VARIANTS:
        vs = v_stats[vname]
        v_arr = np.asarray(variant_mrr[vname], dtype=np.float64)
        ci_all = BAC.molecule_cluster_paired_bootstrap(v_arr, base_arr, all_mol_keys, n_boot=2000, seed=BAC.BASE_SEED)
        by_st_ci: dict[str, Any] = {}
        for s in BAC.STRATA:
            msk = strata_np == s
            mk_s = [all_mol_keys[j] for j in np.flatnonzero(msk)]
            ci_s = BAC.molecule_cluster_paired_bootstrap(v_arr[msk], base_arr[msk], mk_s, n_boot=2000, seed=BAC.BASE_SEED)
            by_st_ci[s] = {
                "base_mrr": round(base_per_stratum[s], 6),
                "cand_mrr": round(float(np.mean(v_arr[msk])), 6),
                "delta": round(ci_s["delta"], 6),
                "ci95": [round(ci_s["ci_lo"], 6), round(ci_s["ci_hi"], 6)],
                "gain_mrr_stratum": round(vs["by_stratum_gain_sum"][s] / vs["by_stratum_n"][s], 6),
                "cost_mrr_stratum": round(vs["by_stratum_cost_sum"][s] / vs["by_stratum_n"][s], 6),
            }

        # Exact MRR units across all 8,000 board-molecule evaluations (overall board MRR units)
        c1_gain_overall = vs["c1_gain_mrr_sum"] / total_evals
        c1_cost_overall = vs["c1_cost_mrr_sum"] / total_evals
        c23_cost_all_overall = vs["c23_displaced_all_mrr_cost"] / total_evals
        c23_cost_p2_overall = vs["c23_displaced_place2_mrr_cost"] / total_evals
        c23_cost_p23_overall = vs["c23_displaced_place23_mrr_cost"] / total_evals
        total_cost_overall = (vs["c1_cost_mrr_sum"] + vs["c23_displaced_all_mrr_cost"]) / total_evals
        ratio_c1_vs_c23_all = (c1_gain_overall / c23_cost_all_overall) if c23_cost_all_overall > 0 else float("inf")
        ratio_c1_vs_total_cost = (c1_gain_overall / total_cost_overall) if total_cost_overall > 0 else float("inf")
        ratio_c1_vs_c23_p2 = (c1_gain_overall / c23_cost_p2_overall) if c23_cost_p2_overall > 0 else float("inf")

        variants_out[vname] = {
            "low_cut": low_cut,
            "neural_col": neural_col,
            "max_neural_rank": max_nrank,
            "overall_base_mrr": round(base_overall, 6),
            "overall_cand_mrr": round(float(np.mean(v_arr)), 6),
            "overall_delta": round(ci_all["delta"], 6),
            "overall_ci95": [round(ci_all["ci_lo"], 6), round(ci_all["ci_hi"], 6)],
            "c1_gain_evals": int(vs["c1_gain_evals"]),
            "c1_gain_unique_mols": len(vs["c1_gain_unique_mols"]),
            "c1_gain_mrr_raw_sum": round(vs["c1_gain_mrr_sum"], 6),
            "c1_gain_mrr_c1_units": round(vs["c1_gain_mrr_sum"] / c1_total, 6),
            "c1_gain_mrr_overall_units": round(c1_gain_overall, 6),
            "c1_cost_evals": int(vs["c1_cost_evals"]),
            "c1_cost_unique_mols": len(vs["c1_cost_unique_mols"]),
            "c1_cost_mrr_overall_units": round(c1_cost_overall, 6),
            "c23_triggered_false_evals": int(vs["c23_triggered_evals"]),
            "c23_displaced_place2_evals": int(vs["c23_displaced_place2_evals"]),
            "c23_displaced_place2_unique_mols": len(vs["c23_displaced_place2_unique_mols"]),
            "c23_displaced_place2_mrr_raw_sum": round(vs["c23_displaced_place2_mrr_cost"], 6),
            "c23_displaced_place2_mrr_overall_units": round(c23_cost_p2_overall, 6),
            "c23_displaced_place23_evals": int(vs["c23_displaced_place23_evals"]),
            "c23_displaced_place23_unique_mols": len(vs["c23_displaced_place23_unique_mols"]),
            "c23_displaced_place23_mrr_raw_sum": round(vs["c23_displaced_place23_mrr_cost"], 6),
            "c23_displaced_place23_mrr_overall_units": round(c23_cost_p23_overall, 6),
            "c23_displaced_all_evals": int(vs["c23_displaced_all_evals"]),
            "c23_displaced_all_unique_mols": len(vs["c23_displaced_all_unique_mols"]),
            "c23_displaced_all_mrr_raw_sum": round(vs["c23_displaced_all_mrr_cost"], 6),
            "c23_displaced_all_mrr_overall_units": round(c23_cost_all_overall, 6),
            "c23_accidental_gain_evals": int(vs["c23_accidental_gain_evals"]),
            "c23_accidental_gain_mrr_overall_units": round(vs["c23_accidental_gain_mrr_sum"] / total_evals, 6),
            "gain_to_c23_all_cost_ratio": round(ratio_c1_vs_c23_all, 4),
            "gain_to_total_cost_ratio": round(ratio_c1_vs_total_cost, 4),
            "gain_to_c23_place2_cost_ratio": round(ratio_c1_vs_c23_p2, 4),
            "passes_r6_kill_gate_2x_vs_c23_all": bool(c1_gain_overall >= 2.0 * c23_cost_all_overall),
            "passes_r6_kill_gate_2x_vs_total_cost": bool(c1_gain_overall >= 2.0 * total_cost_overall),
            "passes_r6_kill_gate_2x_vs_c23_place2": bool(c1_gain_overall >= 2.0 * c23_cost_p2_overall),
            "by_stratum": by_st_ci,
        }

    out = {
        "schema_version": "w14_t06_m3_diag/v1",
        "profile": PROFILE_NAME,
        "unsupported_knobs": list(spec.unsupported_knobs),
        "n_boards": BAC.DEFAULT_N_BOARDS,
        "board_size": BAC.DEFAULT_BOARD_SIZE,
        "total_evals": total_evals,
        "c1_total_evals": c1_total,
        "casmi_reads": 0,
        "elapsed_seconds": round(time.time() - t0, 2),
        "baseline": {
            "overall_mrr": round(base_overall, 6),
            "per_stratum": {k: round(v, 6) for k, v in base_per_stratum.items()},
            "c1_total_loss_mrr": round(c1_loss_sum / c1_total, 6),
        },
        "class1_loss_split_coarse": c1_coarse,
        "class1_loss_split_detailed": c1_split_out,
        "class1_band_counts": c1_band_counts,
        "variants": variants_out,
    }

    out_path = OUT_DIR / "m3_class1_loss_and_74_e07.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[m3] Wrote {out_path} in {out['elapsed_seconds']}s")
    print(f"[m3] Baseline overall={base_overall:.4f}, C1={base_per_stratum['Class1_twins']:.4f}, "
          f"C2A={base_per_stratum['Class2A_coconut']:.4f}, C2B={base_per_stratum['Class2B_unannot']:.4f}, "
          f"C3A={base_per_stratum['Class3A_1hop']:.4f}, C3B={base_per_stratum['Class3B_cluster']:.4f}")
    print("[m3] Class 1 coarse loss split:")
    for k, v in c1_coarse.items():
        print(f"  {k:32s}: evals={v['n_evals']:4d} (uniq={v['n_unique_mols']:3d}) "
              f"loss_c1={v['loss_mrr_c1']:.4f} ({100*v['share_of_c1_loss']:5.1f}% of C1 loss)")
    print("[m3] Variants summary:")
    for vname, vd in variants_out.items():
        print(f"  {vname:24s}: overall_d={vd['overall_delta']:+.6f} CI={vd['overall_ci95']} | "
              f"C1_gain={vd['c1_gain_mrr_overall_units']:.6f} ({vd['c1_gain_evals']} evals) vs "
              f"C23_cost_all={vd['c23_displaced_all_mrr_overall_units']:.6f} ({vd['c23_displaced_all_evals']} evals, "
              f"P2={vd['c23_displaced_place2_evals']}, P2-3={vd['c23_displaced_place23_evals']}) | "
              f"ratio_all={vd['gain_to_c23_all_cost_ratio']:.2f}x ratio_tot={vd['gain_to_total_cost_ratio']:.2f}x")
    return out


if __name__ == "__main__":
    run_diagnostic()
