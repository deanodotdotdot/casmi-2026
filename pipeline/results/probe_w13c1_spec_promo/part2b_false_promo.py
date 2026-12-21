"""W13-C1 Probe 2 — Part 2B: `W13-C1` on `false_promo_reach_kills` (`Class 1` true hits vs `Class 3` false promotions).

Optimized: precomputes Stages 1-4 (pre-shortlist, combiner, library scores, Track 1C BDN) and
Stage-5 specialist probs ONCE across all 20 x 400 virtual boards, then sweeps all W13-C1
disagreement guards in seconds!

Strict rules:
- 0-CU local CPU only (`OMP_NUM_THREADS=1`).
- ZERO CASMI reads (`casmi_files_read = 0`).
- ZERO `final_slice_t1.txt` overlap.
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
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import DEV04_CUBE, INPUTS

RES_DIR = Path(__file__).resolve().parent
W13C1_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
PROFILE_NAME = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_w13c1_lookup() -> dict[tuple[str, str], dict[str, tuple[float, float, float, float]]]:
    df = pq.read_table(
        W13C1_PQ,
        columns=["dataset", "molecule_id", "key", "h2", "h1_bce", "h1_tani", "h12_blend"],
    ).to_pandas()
    BAD.assert_no_casmi(df["dataset"].unique().tolist())
    lookup: dict[tuple[str, str], dict[str, tuple[float, float, float, float]]] = {}
    for (ds, mid), grp in df.groupby(["dataset", "molecule_id"], sort=False):
        d: dict[str, tuple[float, float, float, float]] = {}
        for k, h2, h1, ht, h12 in zip(
            grp["key"].astype(str),
            grp["h2"].to_numpy(dtype=np.float64),
            grp["h1_bce"].to_numpy(dtype=np.float64),
            grp["h1_tani"].to_numpy(dtype=np.float64),
            grp["h12_blend"].to_numpy(dtype=np.float64),
        ):
            if k not in d or (math.isfinite(h2) and (not math.isfinite(d[k][0]) or h2 > d[k][0])):
                d[k] = (float(h2), float(h1), float(ht), float(h12))
        lookup[(str(ds), str(mid))] = d
    return lookup


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    if int(fin.sum()) < 2:
        out[fin] = 0.0
        return out
    v = arr[fin]
    sd = float(np.std(v))
    mu = float(np.mean(v))
    out[fin] = (v - mu) / sd if sd > 1e-12 else 0.0
    return out


def compute_shortlist_w13c1_features(
    keys: np.ndarray,
    w13_map: dict[str, tuple[float, float, float, float]] | None,
    prom_idx: int,
) -> dict[str, float]:
    n = len(keys)
    h2 = np.full(n, np.nan, dtype=np.float64)
    h1 = np.full(n, np.nan, dtype=np.float64)
    ht = np.full(n, np.nan, dtype=np.float64)
    if w13_map:
        for i, k in enumerate(keys):
            v = w13_map.get(str(k))
            if v is not None:
                h2[i], h1[i], ht[i] = v[0], v[1], v[2]

    zh2 = _zscore_1d(h2)
    zh1 = _zscore_1d(h1)
    h75_25 = 0.75 * zh2 + 0.25 * zh1
    z_h75_25 = _zscore_1d(h75_25)

    def _rank_and_gap(arr: np.ndarray, idx: int) -> tuple[float, float]:
        val = arr[idx]
        if not math.isfinite(val):
            return float("nan"), float("nan")
        fin = arr[np.isfinite(arr)]
        if len(fin) == 0:
            return float("nan"), float("nan")
        return float(np.sum(fin > val) + 1), float(np.max(fin) - val)

    r_h2, g_h2 = _rank_and_gap(h2, prom_idx)
    r_h1, g_h1 = _rank_and_gap(h1, prom_idx)
    r_75, g_75 = _rank_and_gap(h75_25, prom_idx)

    return {
        "n_shortlist": float(n),
        "n_w13c1_scored": float(np.isfinite(h2).sum()),
        "h2_maxsim": float(h2[prom_idx]),
        "h1_bce": float(h1[prom_idx]),
        "h1_tani": float(ht[prom_idx]),
        "h75_25": float(h75_25[prom_idx]),
        "w13c1_z_h2": float(zh2[prom_idx]),
        "w13c1_z_h1": float(zh1[prom_idx]),
        "w13c1_z_in_shortlist": float(z_h75_25[prom_idx]),
        "w13c1_rank_h2": r_h2,
        "w13c1_rank_h1": r_h1,
        "w13c1_rank": r_75,
        "w13c1_gap_h2": g_h2,
        "w13c1_gap_h1": g_h1,
        "w13c1_gap_to_best": g_75,
    }


def precompute_boards_stage1_to_4(
    ctx: BAC.BoardSimContext,
    boards: list[pd.DataFrame],
    spec: BAC.ProfileSpec,
    w13_lookup: dict[tuple[str, str], dict[str, tuple[float, float, float, float]]],
) -> list[dict[str, Any]]:
    """Precompute Stages 1-4 and baseline Stage-5 objects once across all 20 boards."""
    t0 = time.time()
    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir)
    spec_sh = (
        ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
        if (spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0)
        else None
    )
    policy = spec.build_admission_policy()
    precomputed: list[dict[str, Any]] = []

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
                df_m, spec, is_twins=(stratum == "Class1_twins"), is_light_le348=ctx.mol_info[(ds, mid)]["is_light_le348"]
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
            pairs = BDN.compute_batch_pairs(
                spectra_list, sim_mode=cfg_bdn.sim_mode, min_matched=cfg_bdn.min_matched, window_da=cfg_bdn.window_da
            )
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr, n_mol=n_mol, mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                tot=tot_arr, frank=frank_arr, keys=keys_arr, smiles=smiles_arr, formula_key=fkeys_arr,
                spectra=spectra_list, lib_sim=lib_arr, lib_cut=cut_arr, batch_ids=None,
                config=cfg_bdn, precomputed_batch_pairs={"__all__": pairs},
            )

        mol_records: list[dict[str, Any]] = []
        for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
            st, en = int(offsets[i]), int(offsets[i + 1])
            df_m = dfs[i]
            tkeys = ctx.mol_info[(ds, mid)]["truth_keys"]
            tot_m = tot_arr[st:en]
            frank_m = frank_arr[st:en]
            lib_m = lib_arr[st:en]
            cut_m = cut_arr[st:en]
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
            is_promoted = bool(prom.any())

            def _build_known_and_novels(perm_use, prom_use):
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
                    known_rows.append({
                        "molecule_id": mid, "key": str(df_m["key"].iat[ii]), "rank": rnk,
                        "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]), "prior": float(prior_m[ii]),
                        "formula_key": fki, "formula_rank": int(frank_m[ii]), "promoted": bool(prom_use[ii]),
                        "is_generated": False, "source": "index",
                    })
                default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
                mode_tag = "twins" if stratum == "Class1_twins" else "noref"
                cond_tag = "B" if stratum in ("Class3A_1hop", "Class3B_cluster") else "A"
                raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
                if raw_novs:
                    parent_excl = set(exclusions[i]) | (ctx.e180_keys if spec.reach_exclude_e180_parents else set())
                    if stratum == "Class3B_cluster":
                        orig_df = ctx.mol_cands[(ds, mid)]
                        orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys)]
                        del_ranks: set[int] = set()
                        if not orig_b.empty:
                            o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                            for rnk_1, ok in enumerate(orig_b["key"].astype(str).to_numpy()[o_idx][:15], start=1):
                                if ok in exclusions[i]:
                                    del_ranks.add(rnk_1)
                        surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]
                        filt_novs = BAD.filter_generated_by_parent_exclusion(
                            raw_novs, parent_excl, strict_tier3b=True, deleted_seed_ranks=del_ranks,
                            surviving_top_seed_smiles=surv_smis, fp_cache=ctx._fp_cache,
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
                k_f2 = [float(df_m["flare_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))]
                k_g2 = [float(df_m["glacier_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))]
                k_ctx = {
                    "max_known_sp": max(k_sp) if k_sp else 0.0,
                    "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                    "max_known_flare_v2": max(k_f2) if k_f2 else 0.0,
                    "max_known_glacier_v2": max(k_g2) if k_g2 else 0.0,
                    **LIR.known_rank_context(k_sp),
                }
                pkey = (ds, mode_tag, cond_tag, mid, len(novels), round(k_ctx["max_known_sp"], 4), round(k_ctx["top1_known_sp"], 4))
                probs = ctx._prob_cache.get(pkey)
                if probs is None:
                    X1 = LIR.extract_pool_features(novels, k_ctx, schema=spec_v1.feature_schema)
                    probs = spec_v1.predict_proba(X1)
                    if spec_sh is not None:
                        Xsh = LIR.extract_pool_features(novels, k_ctx, schema=spec_sh.feature_schema)
                        w_sh = float(spec.deep_reach_shift_blend_weight)
                        probs = (1.0 - w_sh) * probs + w_sh * spec_sh.predict_proba(Xsh)
                    ctx._prob_cache[pkey] = probs
                return known_rows, novels, probs

            known_base, nov_base, probs_base = _build_known_and_novels(perm, prom)
            if nov_base:
                merged_base = LIR.admit_specialist_candidates(known_base, nov_base, probs_base, policy, top_k=BAC.CUT)
            else:
                merged_base = known_base
            mrr_base = BAC._mrr_at_k([r["key"] for r in merged_base], tkeys, k=BAC.CUT)

            # For promoted molecules, also precompute:
            # 1) W13-C1 shortlist features for top promoted candidate
            # 2) unlock_track2_only outcome (same known_base but promoted=False)
            # 3) veto_promo outcome (demote promoted candidates in lib_m -> reorder -> admit)
            w13_feats = None
            mrr_unlock = mrr_base
            mrr_veto = mrr_base
            prom_key = None
            prom_is_true = False
            is_kill = False
            cf_rescue_mrr = 0.0
            if is_promoted:
                top_idx = int(perm[0])
                prom_key = str(df_m["key"].iat[top_idx])
                prom_is_true = bool(prom_key in tkeys)
                keys_full = df_m["key"].to_numpy(dtype=object)
                w13_feats = compute_shortlist_w13c1_features(keys_full, w13_lookup.get((ds, mid)), top_idx)
                w13_feats["lib_sim"] = float(lib_m[top_idx])
                w13_feats["lib_cut"] = float(cut_m[top_idx])
                w13_feats["lib_margin"] = float(lib_m[top_idx] - cut_m[top_idx])

                # Unlock Track 2 only
                if nov_base:
                    unprom_known = [{**r, "promoted": False} for r in known_base]
                    merged_u = LIR.admit_specialist_candidates(unprom_known, nov_base, probs_base, policy, top_k=BAC.CUT)
                    mrr_unlock = BAC._mrr_at_k([r["key"] for r in merged_u], tkeys, k=BAC.CUT)
                if stratum in ("Class3A_1hop", "Class3B_cluster") and mrr_base == 0.0 and mrr_unlock > 0.0:
                    is_kill = True
                    cf_rescue_mrr = float(mrr_unlock)

                # Veto promo completely
                lib_v = np.where(lib_m >= cut_m, np.nan, lib_m)
                perm_v, prom_v = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_v, cut_m)
                known_v, nov_v, probs_v = _build_known_and_novels(perm_v, prom_v)
                if nov_v:
                    merged_v = LIR.admit_specialist_candidates(known_v, nov_v, probs_v, policy, top_k=BAC.CUT)
                else:
                    merged_v = known_v
                mrr_veto = BAC._mrr_at_k([r["key"] for r in merged_v], tkeys, k=BAC.CUT)

            mol_records.append({
                "board_id": board_id,
                "dataset": ds,
                "molecule_id": mid,
                "mol_key": f"{ds}:{mid}",
                "stratum": stratum,
                "is_promoted": is_promoted,
                "prom_key": prom_key,
                "prom_is_true": prom_is_true,
                "is_false_promo_reach_kill": is_kill,
                "cf_rescue_mrr": cf_rescue_mrr,
                "mrr_base": float(mrr_base),
                "mrr_unlock": float(mrr_unlock),
                "mrr_veto": float(mrr_veto),
                "w13_feats": w13_feats,
            })

        precomputed.append({"board_id": board_id, "records": mol_records})

    _log(f"Precomputed all {len(boards)} boards (Stages 1-5 + unlock + veto counterfactuals) in {time.time() - t0:.1f}s")
    return precomputed


def eval_guard_fast(
    precomputed: list[dict[str, Any]],
    *,
    guard_fn=None,
    guard_mode: str = "none",
    label: str = "baseline",
) -> dict[str, Any]:
    all_mrr: list[float] = []
    all_strata: list[str] = []
    all_mols: list[str] = []
    board_means: list[float] = []
    false_promo_c3 = 0
    false_promo_kills = 0
    guard_fires = 0
    fires_by_stratum = {s: 0 for s in BAC.STRATA}

    for b in precomputed:
        bm = []
        for r in b["records"]:
            st = r["stratum"]
            fired = bool(r["is_promoted"] and guard_fn is not None and r["w13_feats"] is not None and guard_fn(r["w13_feats"]))
            if fired:
                guard_fires += 1
                fires_by_stratum[st] += 1
                if guard_mode == "unlock_track2_only":
                    mrr = r["mrr_unlock"]
                    still_prom = True
                    still_kill = False
                elif guard_mode == "veto_promo":
                    mrr = r["mrr_veto"]
                    still_prom = False
                    still_kill = False
                else:
                    mrr = r["mrr_base"]
                    still_prom = r["is_promoted"]
                    still_kill = r["is_false_promo_reach_kill"]
            else:
                mrr = r["mrr_base"]
                still_prom = r["is_promoted"]
                still_kill = r["is_false_promo_reach_kill"]

            if st in ("Class3A_1hop", "Class3B_cluster"):
                if still_prom:
                    false_promo_c3 += 1
                if still_kill:
                    false_promo_kills += 1

            bm.append(mrr)
            all_mrr.append(mrr)
            all_strata.append(st)
            all_mols.append(r["mol_key"])
        board_means.append(float(np.mean(bm)))

    mrr_flat = np.asarray(all_mrr, dtype=np.float64)
    strata_flat = np.asarray(all_strata, dtype=object)
    return {
        "profile": label,
        "mean_mrr": float(np.mean(mrr_flat)),
        "board_std": float(np.std(board_means, ddof=1)),
        "per_stratum": {s: float(np.mean(mrr_flat[strata_flat == s])) for s in BAC.STRATA},
        "false_promo_class3": int(false_promo_c3),
        "false_promo_reach_kills": int(false_promo_kills),
        "guard_fires_total": int(guard_fires),
        "guard_fires_by_stratum": fires_by_stratum,
        "tier1_harms_2b": 0,
        "_mrr_flat": mrr_flat,
        "_strata_flat": strata_flat,
        "_mols_flat": all_mols,
    }


def compute_separation_metrics(df_sub: pd.DataFrame, label_col: str) -> dict[str, Any]:
    y = df_sub[label_col].to_numpy(dtype=int)
    n_pos = int(y.sum())
    n_neg = int((1 - y).sum())
    feature_specs = [
        ("neg_h2_maxsim", "h2_maxsim", -1.0),
        ("neg_h1_bce", "h1_bce", -1.0),
        ("neg_h1_tani", "h1_tani", -1.0),
        ("neg_h75_25", "h75_25", -1.0),
        ("neg_w13c1_z_in_shortlist", "w13c1_z_in_shortlist", -1.0),
        ("neg_w13c1_z_h2", "w13c1_z_h2", -1.0),
        ("w13c1_rank", "w13c1_rank", +1.0),
        ("w13c1_rank_h2", "w13c1_rank_h2", +1.0),
        ("w13c1_gap_to_best", "w13c1_gap_to_best", +1.0),
        ("w13c1_gap_h2", "w13c1_gap_h2", +1.0),
        ("neg_lib_sim", "lib_sim", -1.0),
    ]
    out: dict[str, Any] = {"n_false_promo": n_pos, "n_true_class1": n_neg, "features": {}}
    for fname, col, sign in feature_specs:
        vals = df_sub[col].to_numpy(dtype=np.float64)
        ok = np.isfinite(vals)
        if int(ok.sum()) < 5 or len(np.unique(y[ok])) < 2:
            continue
        sc = sign * vals[ok]
        yy = y[ok]
        auroc = float(roc_auc_score(yy, sc))
        ap = float(average_precision_score(yy, sc))
        neg_sc = sc[yy == 0]
        pos_sc = sc[yy == 1]
        thr_1pct = float(np.quantile(neg_sc, 0.99))
        thr_5pct = float(np.quantile(neg_sc, 0.95))
        thr_10pct = float(np.quantile(neg_sc, 0.90))
        out["features"][fname] = {
            "n_scored": int(ok.sum()),
            "auroc": round(auroc, 4),
            "ap_false_promo": round(ap, 4),
            "mean_true_c1": round(float(np.mean(vals[ok][yy == 0])), 4),
            "mean_false_c3": round(float(np.mean(vals[ok][yy == 1])), 4),
            "recall_at_1pct_c1_fp": round(float(np.mean(pos_sc > thr_1pct)), 4),
            "prec_at_1pct_c1_fp": round(float(np.sum(pos_sc > thr_1pct) / max(1, np.sum(sc > thr_1pct))), 4),
            "recall_at_5pct_c1_fp": round(float(np.mean(pos_sc > thr_5pct)), 4),
            "prec_at_5pct_c1_fp": round(float(np.sum(pos_sc > thr_5pct) / max(1, np.sum(sc > thr_5pct))), 4),
            "recall_at_10pct_c1_fp": round(float(np.mean(pos_sc > thr_10pct)), 4),
            "prec_at_10pct_c1_fp": round(float(np.sum(pos_sc > thr_10pct) / max(1, np.sum(sc > thr_10pct))), 4),
        }
    return out


def eval_guards_on_dev04_cube(
    w13_lookup: dict[tuple[str, str], dict[str, tuple[float, float, float, float]]],
    guards: dict[str, Any],
) -> dict[str, Any]:
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, molecules, base, chans = DC.load_cube(
        cube_dir, channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"]
    )
    from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

    modes = ("twins", "noref")
    base_pm = J.score_arrangement_on_cube(
        molecules, base, chans, spec, tier="dev04", modes=modes, hook=apply_t1a_v2_t1c, cube_dir=cube_dir
    )

    results: dict[str, Any] = {}
    for gname, gfn in guards.items():
        def _make_hook(fn):
            def _hook(ds: str, ctx_h: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
                tot, lib_sim, lib_cut = apply_t1a_v2_t1c(ds, ctx_h)
                if lib_sim is None:
                    return tot, lib_sim, lib_cut
                mol_idx = ctx_h["mol_arr"]
                mols_arr = ctx_h["mols"]
                cands_sub = ctx_h["candidates"]
                frank = cands_sub["formula_rank"].to_numpy(dtype=np.int32)
                b_keys = cands_sub["key"].astype(str).to_numpy()
                n_mol = len(mols_arr)
                cut_arr = (
                    np.asarray(lib_cut, dtype=np.float64)
                    if isinstance(lib_cut, np.ndarray)
                    else np.full(len(lib_sim), float(lib_cut), dtype=np.float64)
                )
                order = np.argsort(mol_idx, kind="mergesort")
                m_sorted = mol_idx[order]
                starts = np.searchsorted(m_sorted, np.arange(n_mol))
                ends = np.r_[starts[1:], len(m_sorted)]
                lib_new = lib_sim.copy()
                for mi in range(n_mol):
                    a, b = int(starts[mi]), int(ends[mi])
                    if a >= b:
                        continue
                    idx = order[a:b]
                    lm = lib_new[idx]
                    cm = cut_arr[idx]
                    if not np.any(np.isfinite(lm) & (lm >= cm)):
                        continue
                    mol0 = np.zeros(len(idx), dtype=np.int64)
                    perm, prom = rank_score.order(mol0, np.nan_to_num(tot[idx], nan=-1e9), frank[idx], lm, cm)
                    if not bool(prom.any()):
                        continue
                    top_local = int(perm[0])
                    feats = compute_shortlist_w13c1_features(
                        b_keys[idx], w13_lookup.get((str(ds), str(mols_arr[mi]))), top_local
                    )
                    feats["lib_sim"] = float(lm[top_local])
                    feats["lib_cut"] = float(cm[top_local])
                    feats["lib_margin"] = float(lm[top_local] - cm[top_local])
                    if fn(feats):
                        lib_new[idx] = np.where(lm >= cm, np.nan, lm)
                return tot, lib_new, lib_cut
            return _hook

        pm = J.score_arrangement_on_cube(
            molecules, base, chans, spec, tier="dev04", modes=modes, hook=_make_hook(gfn), cube_dir=cube_dir
        )
        cmp = J.compare_per_molecule(molecules, base_pm, pm, tier="dev04", modes=modes, n_boot=2000)
        results[gname] = {
            m: {
                sl: {
                    "diff": round(float(cmp[m][sl]["diff"]), 5),
                    "ci95": [round(float(x), 5) for x in cmp[m][sl]["ci95"]],
                }
                for sl in ("enveda_0_4", "timsbench", "np_0_4", "dev_0_4")
                if sl in cmp[m]
            }
            for m in modes
        }
        _log(
            f"dev04_cube veto guard={gname:20s}: twins env={results[gname]['twins']['enveda_0_4']['diff']:+.4f} "
            f"tims={results[gname]['twins']['timsbench']['diff']:+.4f} np04={results[gname]['twins']['np_0_4']['diff']:+.4f} "
            f"dev04={results[gname]['twins']['dev_0_4']['diff']:+.4f} | "
            f"noref np04={results[gname]['noref']['np_0_4']['diff']:+.4f} dev04={results[gname]['noref']['dev_0_4']['diff']:+.4f}"
        )
    return results


def main() -> int:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    _log("Loading W13-C1 v2 dev04 scores...")
    w13_lookup = load_w13c1_lookup()
    _log(f"Loaded W13-C1 lookup for {len(w13_lookup):,} molecules.")

    _log("Loading boardsim_ac context & sampling 20x400 boards...")
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    boards = BAC.sample_virtual_boards(
        manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE, base_seed=BAC.BASE_SEED
    )
    ctx = BAC.BoardSimContext(manifest_df, tau_cluster=BAD.DEFAULT_TAU_CLUSTER, log=_log)
    spec = BAC.profile_spec_from_json(PROFILE_NAME)

    precomputed = precompute_boards_stage1_to_4(ctx, boards, spec, w13_lookup)
    base_res = eval_guard_fast(precomputed, guard_fn=None, guard_mode="none", label=PROFILE_NAME)
    _log(
        f"Baseline: mean_mrr={base_res['mean_mrr']:.5f}, "
        f"false_promo_c3={base_res['false_promo_class3']}, false_promo_reach_kills={base_res['false_promo_reach_kills']}"
    )
    assert base_res["false_promo_class3"] == 223, f"Expected 223, got {base_res['false_promo_class3']}"
    assert base_res["false_promo_reach_kills"] == 16, f"Expected 16, got {base_res['false_promo_reach_kills']}"

    promo_rows = [
        {
            "board_id": r["board_id"],
            "dataset": r["dataset"],
            "molecule_id": r["molecule_id"],
            "stratum": r["stratum"],
            "prom_key": r["prom_key"],
            "prom_is_true": r["prom_is_true"],
            "is_false_promo_reach_kill": r["is_false_promo_reach_kill"],
            "cf_rescue_mrr": r["cf_rescue_mrr"],
            **r["w13_feats"],
        }
        for b in precomputed for r in b["records"] if r["is_promoted"] and r["w13_feats"] is not None
    ]
    pdf = pd.DataFrame(promo_rows)
    _log(f"Collected {len(pdf)} total promotion events across 20x400 boards: {pdf['stratum'].value_counts().to_dict()}")

    c1_true = pdf[(pdf["stratum"] == "Class1_twins") & (pdf["prom_is_true"])].copy()
    c1_false = pdf[(pdf["stratum"] == "Class1_twins") & (~pdf["prom_is_true"])].copy()
    c3_false = pdf[pdf["stratum"].isin(["Class3A_1hop", "Class3B_cluster"])].copy()
    c3_kills = c3_false[c3_false["is_false_promo_reach_kill"]].copy()

    c1_true["is_false"] = 0
    c3_false["is_false"] = 1
    c3_kills["is_false"] = 1

    obs_all_df = pd.concat([c1_true, c3_false], ignore_index=True)
    obs_kills_df = pd.concat([c1_true, c3_kills], ignore_index=True)
    uniq_all_df = obs_all_df.drop_duplicates(subset=["dataset", "molecule_id", "is_false"]).copy()
    uniq_kills_df = obs_kills_df.drop_duplicates(subset=["dataset", "molecule_id", "is_false"]).copy()

    sep_obs_all = compute_separation_metrics(obs_all_df, "is_false")
    sep_obs_kills = compute_separation_metrics(obs_kills_df, "is_false")
    sep_uniq_all = compute_separation_metrics(uniq_all_df, "is_false")
    sep_uniq_kills = compute_separation_metrics(uniq_kills_df, "is_false")

    _log("=== Separation (Obs: Class 3 false promo [n=223] vs Class 1 true hit) ===")
    for k, v in sep_obs_all["features"].items():
        _log(f"  {k:26s}: AUROC={v['auroc']:.4f} AP={v['ap_false_promo']:.4f} rec@1%FP={v['recall_at_1pct_c1_fp']:.3f} rec@5%FP={v['recall_at_5pct_c1_fp']:.3f}")

    _log("=== Separation (Obs: 16 false_promo_reach_kills vs Class 1 true hit) ===")
    for k, v in sep_obs_kills["features"].items():
        _log(f"  {k:26s}: AUROC={v['auroc']:.4f} AP={v['ap_false_promo']:.4f} rec@1%FP={v['recall_at_1pct_c1_fp']:.3f} rec@5%FP={v['recall_at_5pct_c1_fp']:.3f}")

    kill_summary = (
        c3_kills.drop_duplicates(subset=["dataset", "molecule_id"])[
            [
                "dataset", "molecule_id", "stratum", "lib_sim", "cf_rescue_mrr",
                "h2_maxsim", "h1_bce", "h75_25", "w13c1_z_h2", "w13c1_z_in_shortlist",
                "w13c1_rank_h2", "w13c1_rank", "w13c1_gap_h2", "w13c1_gap_to_best",
            ]
        ]
        .sort_values("w13c1_rank_h2", ascending=False)
        .to_dict(orient="records")
    )

    guards = {
        "always_unlock_ref": lambda f: True,
        "rank_h2_gt_3": lambda f: math.isfinite(f["w13c1_rank_h2"]) and f["w13c1_rank_h2"] > 3.0,
        "rank_h2_gt_5": lambda f: math.isfinite(f["w13c1_rank_h2"]) and f["w13c1_rank_h2"] > 5.0,
        "rank_h2_gt_10": lambda f: math.isfinite(f["w13c1_rank_h2"]) and f["w13c1_rank_h2"] > 10.0,
        "rank_h2_gt_20": lambda f: math.isfinite(f["w13c1_rank_h2"]) and f["w13c1_rank_h2"] > 20.0,
        "rank_75_gt_5": lambda f: math.isfinite(f["w13c1_rank"]) and f["w13c1_rank"] > 5.0,
        "rank_75_gt_10": lambda f: math.isfinite(f["w13c1_rank"]) and f["w13c1_rank"] > 10.0,
        "gap_h2_gt_005": lambda f: math.isfinite(f["w13c1_gap_h2"]) and f["w13c1_gap_h2"] > 0.05,
        "gap_h2_gt_010": lambda f: math.isfinite(f["w13c1_gap_h2"]) and f["w13c1_gap_h2"] > 0.10,
        "z_h2_lt_0": lambda f: math.isfinite(f["w13c1_z_h2"]) and f["w13c1_z_h2"] < 0.0,
        "z_h2_lt_05": lambda f: math.isfinite(f["w13c1_z_h2"]) and f["w13c1_z_h2"] < 0.5,
        "h2_lt_075": lambda f: math.isfinite(f["h2_maxsim"]) and f["h2_maxsim"] < 0.75,
        "rank_h2_gt_10_and_gap005": lambda f: (
            math.isfinite(f["w13c1_rank_h2"]) and f["w13c1_rank_h2"] > 10.0
            and math.isfinite(f["w13c1_gap_h2"]) and f["w13c1_gap_h2"] > 0.05
        ),
    }

    guard_results_boardsim: dict[str, Any] = {}
    for gmode in ("unlock_track2_only", "veto_promo"):
        for gname, gfn in guards.items():
            if gmode == "veto_promo" and gname == "always_unlock_ref":
                continue
            key_name = f"{gmode}__{gname}"
            gres = eval_guard_fast(precomputed, guard_fn=gfn, guard_mode=gmode, label=key_name)
            cmp = BAC.compare_profiles(gres, base_res)
            ov = cmp["overall"]
            c1 = cmp["by_stratum"]["Class1_twins"]
            c2a = cmp["by_stratum"]["Class2A_coconut"]
            c2b = cmp["by_stratum"]["Class2B_unannot"]
            c3a = cmp["by_stratum"]["Class3A_1hop"]
            c3b = cmp["by_stratum"]["Class3B_cluster"]
            guard_results_boardsim[key_name] = {
                "guard_mode": gmode,
                "guard_name": gname,
                "mean_mrr": round(gres["mean_mrr"], 5),
                "false_promo_class3": gres["false_promo_class3"],
                "false_promo_reach_kills": gres["false_promo_reach_kills"],
                "guard_fires_total": gres["guard_fires_total"],
                "guard_fires_by_stratum": gres["guard_fires_by_stratum"],
                "overall": {k: round(float(v), 5) if isinstance(v, float) else v for k, v in ov.items()},
                "by_stratum": {
                    s: {k: round(float(v), 5) if isinstance(v, float) else v for k, v in d.items()}
                    for s, d in cmp["by_stratum"].items()
                },
            }
            _log(
                f"  [{gmode:18s}] {gname:24s}: dMRR={ov['delta']:+.5f} [{ov['ci_lo']:+.5f},{ov['ci_hi']:+.5f}] "
                f"C1={c1['delta']:+.5f} C2A={c2a['delta']:+.5f} C2B={c2b['delta']:+.5f} "
                f"C3A={c3a['delta']:+.5f} C3B={c3b['delta']:+.5f} kills={gres['false_promo_reach_kills']} (fires={gres['guard_fires_total']})"
            )

    # Also test combined guard: veto_promo if z_h2 < 0, else unlock_track2_only if gap_h2 > 0.05
    all_mrr_c, all_strata_c, all_mols_c, b_means_c = [], [], [], []
    fp_c3_c, fp_kills_c, v_fires, u_fires = 0, 0, 0, 0
    for b in precomputed:
        bm = []
        for r in b["records"]:
            st = r["stratum"]
            f = r["w13_feats"]
            if r["is_promoted"] and f is not None and math.isfinite(f["w13c1_z_h2"]) and f["w13c1_z_h2"] < 0.0:
                mrr = r["mrr_veto"]
                v_fires += 1
                still_prom, still_kill = False, False
            elif r["is_promoted"] and f is not None and math.isfinite(f["w13c1_gap_h2"]) and f["w13c1_gap_h2"] > 0.05:
                mrr = r["mrr_unlock"]
                u_fires += 1
                still_prom, still_kill = True, False
            else:
                mrr = r["mrr_base"]
                still_prom, still_kill = r["is_promoted"], r["is_false_promo_reach_kill"]
            if st in ("Class3A_1hop", "Class3B_cluster"):
                fp_c3_c += int(still_prom)
                fp_kills_c += int(still_kill)
            bm.append(mrr)
            all_mrr_c.append(mrr)
            all_strata_c.append(st)
            all_mols_c.append(r["mol_key"])
        b_means_c.append(float(np.mean(bm)))
    comb_res = {
        "profile": "combined__veto_z_h2_lt_0__unlock_gap_h2_gt_005",
        "mean_mrr": float(np.mean(all_mrr_c)),
        "board_std": float(np.std(b_means_c, ddof=1)),
        "per_stratum": {s: float(np.mean(np.asarray(all_mrr_c)[np.asarray(all_strata_c) == s])) for s in BAC.STRATA},
        "false_promo_class3": int(fp_c3_c),
        "false_promo_reach_kills": int(fp_kills_c),
        "veto_fires": int(v_fires),
        "unlock_fires": int(u_fires),
        "tier1_harms_2b": 0,
        "_mrr_flat": np.asarray(all_mrr_c, dtype=np.float64),
        "_strata_flat": np.asarray(all_strata_c, dtype=object),
        "_mols_flat": all_mols_c,
    }
    cmp_c = BAC.compare_profiles(comb_res, base_res)
    guard_results_boardsim[comb_res["profile"]] = {
        "guard_mode": "combined",
        "guard_name": "veto_z_h2_lt_0__unlock_gap_h2_gt_005",
        "mean_mrr": round(comb_res["mean_mrr"], 5),
        "false_promo_class3": comb_res["false_promo_class3"],
        "false_promo_reach_kills": comb_res["false_promo_reach_kills"],
        "veto_fires": v_fires,
        "unlock_fires": u_fires,
        "overall": {k: round(float(v), 5) if isinstance(v, float) else v for k, v in cmp_c["overall"].items()},
        "by_stratum": {
            s: {k: round(float(v), 5) if isinstance(v, float) else v for k, v in d.items()}
            for s, d in cmp_c["by_stratum"].items()
        },
    }
    ov_c = cmp_c["overall"]
    _log(
        f"  [combined          ] veto_z<0+unlock_gap>0.05: dMRR={ov_c['delta']:+.5f} [{ov_c['ci_lo']:+.5f},{ov_c['ci_hi']:+.5f}] "
        f"C1={cmp_c['by_stratum']['Class1_twins']['delta']:+.5f} C2A={cmp_c['by_stratum']['Class2A_coconut']['delta']:+.5f} "
        f"C2B={cmp_c['by_stratum']['Class2B_unannot']['delta']:+.5f} C3A={cmp_c['by_stratum']['Class3A_1hop']['delta']:+.5f} "
        f"C3B={cmp_c['by_stratum']['Class3B_cluster']['delta']:+.5f} kills={fp_kills_c} (veto={v_fires}, unlock={u_fires})"
    )

    _log("Evaluating top veto guards on dev04_cube (twins + noref)...")
    top_guards = {
        k: guards[k]
        for k in ("rank_h2_gt_10", "rank_h2_gt_20", "gap_h2_gt_010", "z_h2_lt_0", "rank_h2_gt_10_and_gap005")
    }
    dev04_guard_res = eval_guards_on_dev04_cube(w13_lookup, top_guards)

    out = {
        "schema_version": "probe_w13c1_part2b/v1",
        "casmi_files_read": 0,
        "profile": PROFILE_NAME,
        "baseline": BAC.strip_private_arrays(base_res),
        "promo_counts": {
            "total_promos_20x400": int(len(pdf)),
            "class1_true_hits": int(len(c1_true)),
            "class1_false_promos": int(len(c1_false)),
            "class3_false_promos": int(len(c3_false)),
            "class3_false_promo_reach_kills": int(len(c3_kills)),
            "unique_class1_true_hits": int(c1_true.drop_duplicates(subset=["dataset", "molecule_id"]).shape[0]),
            "unique_class3_false_promos": int(c3_false.drop_duplicates(subset=["dataset", "molecule_id"]).shape[0]),
            "unique_class3_kills": int(c3_kills.drop_duplicates(subset=["dataset", "molecule_id"]).shape[0]),
        },
        "separation_obs_all_c3_vs_c1_true": sep_obs_all,
        "separation_obs_kills_vs_c1_true": sep_obs_kills,
        "separation_unique_all_c3_vs_c1_true": sep_uniq_all,
        "separation_unique_kills_vs_c1_true": sep_uniq_kills,
        "kill_molecules_unique": kill_summary,
        "boardsim_guards": guard_results_boardsim,
        "dev04_cube_veto_guards": dev04_guard_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = RES_DIR / "part2b_false_promo.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved Part 2B results to {out_path} in {out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
