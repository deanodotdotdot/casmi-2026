"""Wave 14 T34 (`w14_full`) Phase 1 Strictly OOF Evaluation: `T33 + T35` vs `0.492` & `T33`.

STRICT LOCKS:
  - ZERO `sealed_1_3` reads (`split="dev_2_3"` hard-enforced).
  - ZERO CASMI reads (`assert_no_casmi` hard-enforced).
  - ZERO in-sample `*_nonsealed` scoring (strictly 5-fold cluster-disjoint OOF `T15` + 5-fold OOF `T35` Bayes).
  - ZERO `p_shipped` in T35 novel or vouched heads.
  - Reports all 3 `boardsim_ac.py` `expected_board_mrr` presets (`default`, `m6_joint`, `m6_sub1_calibrated`),
    per-stratum `C1/C2A/C2B/C3A/C3B`, `H_top1`, `dev04` Section 6.1 Joint (`enveda_0_4 + timsbench`,
    `noref` & `twins`), `np_0_4`, `dev_pubchem_only`, promoted Cond A/B protection, and `judge.py` JSON receipts.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import bayes_slot_allocator as BSA  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import specialist_multicond as SM  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w14_t33_fast_bundle import eval_t33_dev_selection as T33E  # noqa: E402
from pipeline.results.w14_t35_bayes_rank1_placer import run_t35_bayes_rank1_placer as R35  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import blend_from_raw_w13c1  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w14_t34_phase1_oof"
EXTLIB_0ISO_PQ = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paired_bootstrap_presets(
    cand_res: Mapping[str, Any],
    base_res: Mapping[str, Any],
    *,
    n_boot: int = 2000,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Paired cluster bootstrap over all 3 canonical `boardsim_ac.py` presets + per-stratum deltas."""
    strata = list(BAC.STRATA)
    c_mrr = np.asarray(cand_res["mrr_arr"], dtype=np.float64)
    b_mrr = np.asarray(base_res["mrr_arr"], dtype=np.float64)
    st = cand_res["strata_arr"]
    cl = cand_res["clusters_arr"]
    uniq_cl, inv = np.unique(cl, return_inverse=True)
    n_cl = len(uniq_cl)

    n_st = len(strata)
    c_sum = np.zeros((n_cl, n_st), dtype=np.float64)
    b_sum = np.zeros((n_cl, n_st), dtype=np.float64)
    cnt = np.zeros((n_cl, n_st), dtype=np.float64)
    for si, sname in enumerate(strata):
        m = st == sname
        np.add.at(c_sum[:, si], inv[m], c_mrr[m])
        np.add.at(b_sum[:, si], inv[m], b_mrr[m])
        np.add.at(cnt[:, si], inv[m], 1.0)

    tot_cnt = np.maximum(cnt.sum(axis=0), 1.0)
    c_means = c_sum.sum(axis=0) / tot_cnt
    b_means = b_sum.sum(axis=0) / tot_cnt
    d_means = c_means - b_means

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    bc_sum = c_sum[boot_idx].sum(axis=1)
    bb_sum = b_sum[boot_idx].sum(axis=1)
    b_cnt = np.maximum(cnt[boot_idx].sum(axis=1), 1.0)
    bd = (bc_sum - bb_sum) / b_cnt  # (n_boot, 5)

    presets_out: dict[str, Any] = {}
    for pname, wmap in BAC.BOARD_WEIGHT_PRESETS.items():
        wvec = np.array([float(wmap[s]) for s in strata], dtype=np.float64)
        c_pt = float(np.dot(c_means, wvec))
        b_pt = float(np.dot(b_means, wvec))
        d_pt = float(np.dot(d_means, wvec))
        bd_p = bd @ wvec
        lo, hi = np.quantile(bd_p, [0.025, 0.975])
        presets_out[pname] = {
            "cand": round(c_pt, 6),
            "base": round(b_pt, 6),
            "delta": round(d_pt, 6),
            "ci95": [round(float(lo), 6), round(float(hi), 6)],
        }

    per_stratum: dict[str, Any] = {}
    for si, sname in enumerate(strata):
        lo, hi = np.quantile(bd[:, si], [0.025, 0.975])
        per_stratum[sname] = {
            "cand": round(float(c_means[si]), 6),
            "base": round(float(b_means[si]), 6),
            "delta": round(float(d_means[si]), 6),
            "ci95": [round(float(lo), 6), round(float(hi), 6)],
        }

    return {
        "n_clusters": int(n_cl),
        "expected_board_mrr": presets_out,
        "per_stratum": per_stratum,
        "h_top1_indb": round(float(cand_res["h_top1_indb"]), 6),
        "mean_gen_in_top25": round(float(cand_res["mean_gen_in_top25"]), 4),
    }


def _precompute_boardsim_t34(
    ctx: BAC.BoardSimContext,
    boards: list,
    spec: BAC.ProfileSpec,
    t07_by_mol: Mapping[tuple[str, str], dict[str, tuple[float, float]]],
    extlib_map: Mapping[tuple[str, str], Mapping[str, float]] | None,
    vouch_cache: Mapping[tuple[str, str], list[dict[str, Any]]],
    cluster_folds: Mapping[tuple[str, str], tuple[str, int]],
    parent_smiles_map: Mapping[str, str],
    arma_oof: Mapping[int, SM.MultiCondSpecialist],
    *,
    attach_t07: bool,
    ext_cutoff: float = 0.82,
    precomputed_bdn: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run exact Stages 1-4 of boardsim_ac (with T07+T08+T27 when spec is w14_fast_bundle)
    and build leak-free T15 OOF + T35 feature records (ZERO p_shipped in T35).
    """
    t0 = time.time()
    if precomputed_bdn is None:
        precomputed_bdn = {}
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
            if attach_t07:
                R35.attach_t07_w13c1_to_df(df_m, t07_by_mol.get((ds, mid)))
            dfs.append(df_m)
            exclusions.append(excl)
            is_twins = stratum == "Class1_twins"
            is_light = ctx.mol_info[(ds, mid)]["is_light_le348"]
            lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec, is_twins=is_twins, is_light_le348=is_light)
            if extlib_map is not None:
                lib_m, cut_m = T33E._apply_extlib_to_mol_lib(
                    df_m, lib_m, cut_m, extlib_map.get((ds, mid)), ext_cutoff=ext_cutoff
                )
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
            board_id = int(board_df["board_id"].iat[0]) if "board_id" in board_df.columns else b_idx
            bkey = f"board_{board_id}"
            if bkey not in precomputed_bdn:
                precomputed_bdn[bkey] = BDN.compute_batch_pairs(
                    spectra_list, sim_mode=cfg_bdn.sim_mode, min_matched=cfg_bdn.min_matched, window_da=cfg_bdn.window_da,
                )
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr, n_mol=n_mol, mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                tot=tot_arr, frank=frank_arr, keys=keys_arr, smiles=smiles_arr,
                formula_key=fkeys_arr, spectra=spectra_list, lib_sim=lib_arr, lib_cut=cut_arr,
                batch_ids=None, config=cfg_bdn, precomputed_batch_pairs={"__all__": precomputed_bdn[bkey]},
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
                    "p_shipped": np.zeros(0), "p_t15_armA_pure": np.zeros(0), "p_t15_armA_blend50": np.zeros(0),
                    "vouched_rows": [], "p_vouch_spec": np.zeros(0),
                })
                continue

            tot_m = tot_arr[st:en]
            frank_m = frank_arr[st:en]
            lib_m = lib_arr[st:en]
            cut_m = cut_arr[st:en]
            mol0 = np.zeros(en - st, dtype=np.int64)
            perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
            is_promoted = bool(prom.any())
            top_perm = perm[:R35.CUT]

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

            def _filter_gen(rows_in, p_excl: set[str]) -> list[dict[str, Any]]:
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
                sv = float(g.get("sp_neural", float("nan")))
                if not math.isfinite(sv):
                    continue
                f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                gc = dict(g)
                gc["formula"] = float(f_val)
                gc["formula_rank"] = int(f_rnk)
                gc["sp_plus_f"] = sv + float(f_val)
                novels.append(gc)

            if novels:
                X1 = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_v1.feature_schema)
                p_ship = ship_v1.predict_proba(X1)
                if ship_sh is not None and w_sh > 0.0:
                    Xs = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_sh.feature_schema)
                    p_ship = (1.0 - w_sh) * p_ship + w_sh * ship_sh.predict_proba(Xs)
                Xn_v3 = SM.extract_multicond_features(
                    novels, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3_W13C1,
                    parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                )
                p_a_pure = arma_oof[int(fold)].predict_proba(Xn_v3)
                p_a_blend50 = 0.50 * p_a_pure + 0.50 * p_ship
            else:
                p_ship = np.zeros(0, dtype=np.float64)
                p_a_pure = np.zeros(0, dtype=np.float64)
                p_a_blend50 = np.zeros(0, dtype=np.float64)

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
                            if not R35._is_parent_grounded(vr):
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
                                **vr, "molecule_id": mid, "key": vk, "smiles": str(smiles_m_all[ii]),
                                "formula_key": int(fk_m[ii]), "formula_rank": int(frank_m[ii]),
                                "formula": f_v, "sp_neural": sp_n, "sp_plus_f": sp_n + f_v,
                                "score": float(tot_m[ii]), "base_rank": int(base_rnk), "rank": int(base_rnk),
                                "glacier_v2": float(gl_m_all[ii]), "ranker_z": float(rk_m_all[ii]),
                                "flare_v1": float(f1_m_all[ii]), "flare_v2": float(f2_m_all[ii]),
                                "iceberg_bf": float(ice_m_all[ii]),
                            })
                        if vouched_rows:
                            Xv = SM.extract_multicond_features(
                                vouched_rows, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3_W13C1,
                                parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                            )
                            p_vouch_pure = arma_oof[int(fold)].predict_proba(Xv)

            recs.append({
                "ds": ds, "mid": mid, "mol_key": f"{ds}:{mid}", "cluster_id": cid, "fold": int(fold),
                "stratum": stratum, "tkeys": tkeys, "is_promoted": is_promoted,
                "known_rows": known_rows, "consensus_by_key": consensus_by_key,
                "novels": novels, "p_shipped": p_ship,
                "p_t15_armA_pure": p_a_pure, "p_t15_armA_blend50": p_a_blend50,
                "vouched_rows": vouched_rows, "p_vouch_spec": p_vouch_pure,
            })
        out_boards.append({"board_idx": b_idx, "recs": recs})
    _log(f"Precomputed boardsim ({spec.name}, t07={attach_t07}, t27={extlib_map is not None}) in {time.time()-t0:.1f}s.")
    return out_boards


def _precompute_dev04_t34(
    univ: Mapping[str, Any],
    *,
    mode: str,
    vouch_cache: Mapping[tuple[str, str], list[dict[str, Any]]],
    extlib_map: Mapping[tuple[str, str], Mapping[str, float]] | None,
    ship_v1,
    ship_sh,
    w_sh: float,
    arma_oof: Mapping[int, SM.MultiCondSpecialist],
    oof_allocators: Mapping[int, BSA.BayesSlotAllocator],
    apply_t08_cond: bool,
    w_base: float = 0.02,
    w_pub: float = 0.35,
    ext_cutoff: float = 0.82,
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

    for ds in R35.DEV04_DATASETS:
        ds_recs: list[dict[str, Any]] = []
        ds_pairs = [p for p in sorted(mol_meta.keys()) if p[0] == ds]
        for ds_k, mid in ds_pairs:
            cdf = mol_cands.get((ds_k, mid))
            if cdf is None or cdf.empty:
                continue
            meta = mol_meta[(ds_k, mid)]
            tkeys = meta["truth_keys"]
            _, fold = cluster_folds[(ds_k, mid)]
            alloc = oof_allocators[int(fold)]

            cond_recs: dict[str, dict[str, Any]] = {}
            for cond in ("A", "B"):
                df_m = cdf[~cdf["key"].astype(str).isin(tkeys)].reset_index(drop=True) if cond == "B" else cdf
                if df_m.empty:
                    continue
                tot_base = df_m["tot_base"].to_numpy(dtype=np.float64)
                sp_all_m = df_m["sp_all"].to_numpy(dtype=np.float64)
                f_m = df_m["formula"].to_numpy(dtype=np.float64)
                fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
                frank_m = df_m["formula_rank"].to_numpy(dtype=np.int32)
                prior_m = df_m["prior"].to_numpy(dtype=np.float64)
                sl_m = df_m["in_shortlist"].to_numpy(dtype=bool)
                keys_m_all = df_m["key"].astype(str).to_numpy()
                smiles_m_all = df_m["smiles"].astype(str).to_numpy()
                ann_m = np.array([BAC._is_key_annotated(str(k), flags_by_key, masked_keys=None) for k in keys_m_all], dtype=bool)
                gl_m_all = df_m["glacier_v2"].to_numpy(dtype=np.float64)
                rk_m_all = df_m["cos_ens4"].to_numpy(dtype=np.float64)
                f1_m_all = df_m["flare_v1"].to_numpy(dtype=np.float64)
                f2_m_all = df_m["flare_v2"].to_numpy(dtype=np.float64)
                ice_m_all = df_m["iceberg_bf"].to_numpy(dtype=np.float64)
                w13_h2_all = df_m["w13c1_h2"].to_numpy(dtype=np.float64)
                w13_h1_all = df_m["w13c1_h1_bce"].to_numpy(dtype=np.float64)

                if apply_t08_cond and bool(sl_m.any()):
                    sl_idx = np.flatnonzero(sl_m)
                    sp_new_sl, _ = blend_from_raw_w13c1(
                        sp_all_m[sl_idx],
                        w13_h2_all[sl_idx],
                        w13_h1_all[sl_idx],
                        np.zeros(len(sl_idx), dtype=np.int64),
                        1,
                        base_score=tot_base[sl_idx],
                        is_pubchem_only=~ann_m[sl_idx],
                        mode="mol_top1_pubchem",
                        w_base=w_base,
                        w_pub=w_pub,
                        h1_frac=0.25,
                    )
                    sp_m = sp_all_m.copy()
                    sp_m[sl_idx] = sp_new_sl
                    tot_m = tot_base.copy()
                    tot_m[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_all_m[sl_idx])
                    sp_f_m = sp_m + f_m
                else:
                    tot_m = tot_base
                    sp_m = sp_all_m
                    sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)

                lib_m = df_m["lib_twins_t1a"].to_numpy(dtype=np.float64) if mode == "twins" else df_m["lib_noref_t1a"].to_numpy(dtype=np.float64)
                cut_m = np.full(len(df_m), 0.75, dtype=np.float64)
                e180_m = df_m["e180_mask"].to_numpy(dtype=bool)
                cut_m = np.where(e180_m, np.maximum(cut_m, 0.90), cut_m)
                if extlib_map is not None:
                    lib_m, cut_m = T33E._apply_extlib_to_mol_lib(
                        df_m, lib_m, cut_m, extlib_map.get((ds_k, mid)), ext_cutoff=ext_cutoff
                    )

                mol0 = np.zeros(len(df_m), dtype=np.int64)
                perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
                is_promoted = bool(prom.any())
                top_perm = perm[:R35.CUT]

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
                    known_rows.append({
                        "molecule_id": mid, "key": str(keys_m_all[ii]), "rank": rnk,
                        "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]),
                        "prior": float(prior_m[ii]), "formula_key": fki,
                        "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
                        "is_generated": False, "source": "index",
                        "is_annotated": bool(ann_m[ii]),
                        "lib_sim": float(lib_m[ii]) if math.isfinite(float(lib_m[ii])) else 0.0,
                        "glacier_v2": float(gl_m_all[ii]), "cos_ens4": float(rk_m_all[ii]),
                        "flare_v1": float(f1_m_all[ii]), "flare_v2": float(f2_m_all[ii]),
                    })
                default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)

                k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
                k_f2_vals = [float(f2_m_all[int(ii)]) for ii in top_perm if math.isfinite(float(f2_m_all[int(ii)]))]
                k_g2_vals = [float(gl_m_all[int(ii)]) for ii in top_perm if math.isfinite(float(gl_m_all[int(ii)]))]
                known_ctx_v1 = {
                    "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                    "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                    "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                    "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                    **LIR.known_rank_context(k_sp_vals),
                }
                known_ctx_v3 = SM.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=True)

                parent_excl = (set(tkeys) | e180) if cond == "B" else set(e180)
                raw_novs = reach_novels.get((ds_k, f"{mode}_{cond}", mid), ())
                filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl) if raw_novs else []
                novels: list[dict[str, Any]] = []
                for g in filt_novs:
                    sv = float(g.get("sp_neural", float("nan")))
                    if not math.isfinite(sv):
                        continue
                    f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    novels.append({**g, "formula": float(f_val), "formula_rank": int(f_rnk), "sp_plus_f": sv + float(f_val)})

                if novels:
                    X1 = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_v1.feature_schema)
                    p_ship = ship_v1.predict_proba(X1)
                    if ship_sh is not None and w_sh > 0.0:
                        Xs = LIR.extract_pool_features(novels, known_ctx_v1, schema=ship_sh.feature_schema)
                        p_ship = (1.0 - w_sh) * p_ship + w_sh * ship_sh.predict_proba(Xs)
                    Xn_v3 = SM.extract_multicond_features(
                        novels, known_ctx_v3, schema=SM.FEATURE_SCHEMA_V3_W13C1,
                        parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache,
                    )
                    p_a_pure = arma_oof[int(fold)].predict_proba(Xn_v3)
                    p_a_blend50 = 0.50 * p_a_pure + 0.50 * p_ship
                else:
                    p_ship = np.zeros(0, dtype=np.float64)
                    p_a_pure = np.zeros(0, dtype=np.float64)
                    p_a_blend50 = np.zeros(0, dtype=np.float64)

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
                                if ks in protected_top3 or rnk_pos < 4 or bool(ann_m[ii]):
                                    continue
                                key_to_row_rank[ks] = (ii, rnk_pos)
                            for vr in filt_v:
                                if not R35._is_parent_grounded(vr):
                                    continue
                                vk = str(vr["key"])
                                hit = key_to_row_rank.get(vk)
                                if hit is None:
                                    continue
                                ii, base_rnk = hit
                                sp_n = float(sp_m[ii])
                                if not math.isfinite(sp_n):
                                    continue
                                f_v = float(f_m[ii])
                                vouched_rows.append({
                                    **vr, "molecule_id": mid, "key": vk, "smiles": str(smiles_m_all[ii]),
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
                    novel_rows=novels, novel_spec_probs=p_a_pure,
                    vouched_rows=vouched_rows, vouched_spec_probs=p_vouch_pure,
                )
                cond_recs[cond] = {
                    "ds": ds_k, "mid": mid, "fold": int(fold), "tkeys": tkeys,
                    "is_promoted": is_promoted, "known_rows": known_rows,
                    "novels": novels, "p_shipped": p_ship,
                    "p_t15_armA_pure": p_a_pure, "p_t15_armA_blend50": p_a_blend50,
                    "vouched_rows": vouched_rows,
                    "p_known": pk, "p_novel": pn, "p_vouched": pv_post,
                }
            ds_recs.append({"ds": ds_k, "mid": mid, "tkeys": tkeys, "cond": cond_recs})
        out_by_ds[ds] = ds_recs
    _log(f"Precomputed dev04 [{mode}] (t08={apply_t08_cond}, t27={extlib_map is not None}) in {time.time()-t0:.1f}s.")
    return out_by_ds


def _ds_mean_delta(
    cand_mrr: Mapping[tuple[str, str], float],
    base_mrr: Mapping[tuple[str, str], float],
    ds_filter: str | None = None,
) -> dict[str, Any]:
    pairs = [p for p in cand_mrr if p in base_mrr and (ds_filter is None or p[0] == ds_filter)]
    if not pairs:
        return {"n": 0, "cand": 0.0, "base": 0.0, "delta": 0.0}
    c = np.array([cand_mrr[p] for p in pairs], dtype=np.float64)
    b = np.array([base_mrr[p] for p in pairs], dtype=np.float64)
    return {
        "n": len(pairs),
        "cand": round(float(np.mean(c)), 6),
        "base": round(float(np.mean(b)), 6),
        "delta": round(float(np.mean(c - b)), 6),
    }


def main() -> int:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    _log("=== Wave 14 T34 Phase 1 Strictly OOF Evaluation (`T33 + T35` vs `0.492` & `T33`) ===")

    t07_by_mol = R35.load_t07_raw_w13c1_map()
    univ = R35.load_dev04_universe(t07_by_mol)
    vouch_noref = R35.load_vouch_cache(R35.DEV04_DATASETS, mode="noref")
    vouch_twins = R35.load_vouch_cache(R35.DEV04_DATASETS, mode="twins")
    for k, v in vouch_noref.items():
        vouch_twins.setdefault(k, v)

    arma_oof, _ = R35.get_or_train_t15_oof_models(univ)

    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    bs_ctx = BAC.BoardSimContext(manifest_dev, log=_log)
    assert bs_ctx.casmi_files_read == 0
    boards_dev = BAC.sample_virtual_boards(bs_ctx.manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE)

    # Precompute T27 0-isomer external library gap-fill hits once for boardsim dev_2_3 + dev04
    ext_ref = Reference.from_parquet(EXTLIB_0ISO_PQ)
    extlib_bs = T33E._compute_extlib_map_for_molecules(ext_ref, bs_ctx.mol_cands, cutoff=0.82, min_matched=4)
    extlib_dev04 = T33E._compute_extlib_map_for_molecules(ext_ref, univ["mol_cands"], cutoff=0.82, min_matched=4)
    _log(f"T27 extlib hits: boardsim dev_2_3={len(extlib_bs)} mols, dev04={len(extlib_dev04)} mols.")

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_t33 = BAC.profile_spec_from_json("w14_fast_bundle")
    pol_0492 = spec_0492.build_admission_policy()

    # 1) Precompute 0.492 baseline boardsim (old W13-C1 scores, no T08, no T27)
    precomputed_bdn: dict[str, Any] = {}
    pre_0492 = _precompute_boardsim_t34(
        bs_ctx, boards_dev, spec_0492, t07_by_mol, None, vouch_noref,
        univ["cluster_folds"], univ["parent_smiles_map"], arma_oof,
        attach_t07=False, precomputed_bdn=precomputed_bdn,
    )
    res_0492 = R35._eval_ranker_on_boards(
        pre_0492,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=R35.CUT) if r["novels"] else list(r["known_rows"][:R35.CUT]),
        label="shipped_0492",
    )

    # 2) Precompute T33 stacked base boardsim (T07 + T08(0.02,0.35) + T27)
    T33E._attach_w13c1_to_ctx(bs_ctx, T33E._load_w13c1_map(T33E.T07_SCORES_PQ))
    pre_t33 = _precompute_boardsim_t34(
        bs_ctx, boards_dev, spec_t33, t07_by_mol, extlib_bs, vouch_noref,
        univ["cluster_folds"], univ["parent_smiles_map"], arma_oof,
        attach_t07=True, precomputed_bdn=precomputed_bdn,
    )
    res_t33_oof = R35._eval_ranker_on_boards(
        pre_t33,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA_blend50"], R35.T15_ARMA_POLICY, top_k=R35.CUT) if r["novels"] else list(r["known_rows"][:R35.CUT]),
        label="t33_fast_bundle_oof",
    )

    # 3) Fit strictly 5-fold cluster-disjoint OOF BayesSlotAllocator on T33 base records (ZERO p_shipped!)
    all_t33_recs = [r for b in pre_t33 for r in b["recs"]]
    oof_allocators: dict[int, BSA.BayesSlotAllocator] = {}
    oof_posteriors_by_id: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    diag_k_y, diag_k_p, diag_n_y, diag_n_p, diag_v_y, diag_v_p = [], [], [], [], [], []
    for f in range(5):
        tr_recs = [r for r in all_t33_recs if int(r["fold"]) != f]
        va_recs = [r for r in all_t33_recs if int(r["fold"]) == f]
        alloc = R35.fit_allocator_on_records(tr_recs, novel_prob_key="p_t15_armA_pure", l2=5.0)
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
    _log(f"T34 (T33+T35) OOF posterior head AUROCs: {oof_head_auroc}")

    arm_cfgs: dict[str, BSA.BayesSlotAllocatorConfig] = {
        "t34_full_base_rk15": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=False, vouch_lock_rank1=True,
            rank1_known_scale=1.5, max_novel_insertions=3, max_vouch_insertions=2,
        ),
        "t34_full_base_lockr1": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=True, lock_rank1=True, vouch_lock_rank1=True,
            max_novel_insertions=3, max_vouch_insertions=2,
        ),
        "t34_full_base_novouch": BSA.BayesSlotAllocatorConfig(
            enabled=True, protect_library_hits=True, preserve_known_order=True,
            allow_novel=True, allow_vouched=False, lock_rank1=False, vouch_lock_rank1=True,
            rank1_known_scale=1.5, max_novel_insertions=3, max_vouch_insertions=0,
        ),
    }

    dev23_out: dict[str, Any] = {
        "t33_fast_bundle_vs_0492": _paired_bootstrap_presets(res_t33_oof, res_0492),
    }
    for vname, cfg in arm_cfgs.items():
        def _rank_bs(r: Mapping[str, Any], _c=cfg) -> list[dict[str, Any]]:
            prom_fb = (
                LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA_pure"], R35.T15_ARMA_POLICY, top_k=R35.CUT)
                if (r["is_promoted"] and r["novels"])
                else list(r["known_rows"][:R35.CUT])
            )
            return BSA.allocate_from_posteriors(
                r["known_rows"], oof_posteriors_by_id[id(r)][0],
                novel_rows=r["novels"], p_novel=oof_posteriors_by_id[id(r)][1],
                vouched_rows=r["vouched_rows"], p_vouched=oof_posteriors_by_id[id(r)][2],
                promoted_fallback_rows=prom_fb if r["is_promoted"] else None,
                config=_c, top_k=R35.CUT,
            )
        vres = R35._eval_ranker_on_boards(pre_t33, _rank_bs, label=vname)
        vs0 = _paired_bootstrap_presets(vres, res_0492)
        vst = _paired_bootstrap_presets(vres, res_t33_oof)
        dev23_out[vname] = {"vs_0492": vs0, "vs_t33_fast_bundle": vst}
        _log(
            f"dev_2_3 {vname:22s} |\n"
            f"  vs 0.492: def={vs0['expected_board_mrr']['default']['delta']:+.6f} {vs0['expected_board_mrr']['default']['ci95']} "
            f"| m6={vs0['expected_board_mrr']['m6_joint']['delta']:+.6f} {vs0['expected_board_mrr']['m6_joint']['ci95']} "
            f"| m6_sub1={vs0['expected_board_mrr']['m6_sub1_calibrated']['delta']:+.6f} {vs0['expected_board_mrr']['m6_sub1_calibrated']['ci95']}\n"
            f"            C1={vs0['per_stratum']['Class1_twins']['delta']:+.5f} C2A={vs0['per_stratum']['Class2A_coconut']['delta']:+.5f} "
            f"C2B={vs0['per_stratum']['Class2B_unannot']['delta']:+.5f} C3A={vs0['per_stratum']['Class3A_1hop']['delta']:+.5f} "
            f"C3B={vs0['per_stratum']['Class3B_cluster']['delta']:+.5f} H1={vs0['h_top1_indb']:.5f}\n"
            f"  vs T33:   def={vst['expected_board_mrr']['default']['delta']:+.6f} {vst['expected_board_mrr']['default']['ci95']} "
            f"| m6={vst['expected_board_mrr']['m6_joint']['delta']:+.6f} {vst['expected_board_mrr']['m6_joint']['ci95']} "
            f"| m6_sub1={vst['expected_board_mrr']['m6_sub1_calibrated']['delta']:+.6f} {vst['expected_board_mrr']['m6_sub1_calibrated']['ci95']}"
        )

    # 4) dev04 evaluation (noref & twins) vs BOTH 0.492 and T33 + judge.py receipts
    ship_v1 = bs_ctx.get_specialist(spec_0492.deep_reach_specialist_dir)
    ship_sh = bs_ctx.get_specialist(spec_0492.deep_reach_shift_specialist_dir)
    w_sh = float(spec_0492.deep_reach_shift_blend_weight)

    dev04_out: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        vc = vouch_twins if mode == "twins" else vouch_noref
        pre_0492_d = _precompute_dev04_t34(
            univ, mode=mode, vouch_cache=vc, extlib_map=None,
            ship_v1=ship_v1, ship_sh=ship_sh, w_sh=w_sh,
            arma_oof=arma_oof, oof_allocators=oof_allocators, apply_t08_cond=False,
        )
        pre_t33_d = _precompute_dev04_t34(
            univ, mode=mode, vouch_cache=vc, extlib_map=extlib_dev04,
            ship_v1=ship_v1, ship_sh=ship_sh, w_sh=w_sh,
            arma_oof=arma_oof, oof_allocators=oof_allocators, apply_t08_cond=True,
            w_base=0.02, w_pub=0.35,
        )
        # Override R35.WORK_DIR & R35.RES_DIR so judge JSONs write cleanly to our directory
        orig_w, orig_r = R35.WORK_DIR, R35.RES_DIR
        R35.WORK_DIR, R35.RES_DIR = WORK_DIR, RES_DIR
        try:
            base_res = R35.write_dev04_and_judge(
                pre_0492_d, mode=mode, run_tag="t34_base_0492",
                rank_fn=lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=R35.CUT) if r["novels"] else list(r["known_rows"][:R35.CUT]),
                run_judge=False,
            )
            t33_res = R35.write_dev04_and_judge(
                pre_t33_d, mode=mode, run_tag="t34_ref_t33",
                rank_fn=lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA_blend50"], R35.T15_ARMA_POLICY, top_k=R35.CUT) if r["novels"] else list(r["known_rows"][:R35.CUT]),
                run_judge=False,
            )
            prom_a_pairs = [
                (ds, e["mid"]) for ds, elist in pre_t33_d.items() for e in elist
                if "A" in e["cond"] and e["cond"]["A"]["is_promoted"]
            ]
            prom_b_pairs = [
                (ds, e["mid"]) for ds, elist in pre_t33_d.items() for e in elist
                if "B" in e["cond"] and e["cond"]["B"]["is_promoted"]
            ]
            cfg_rk15 = arm_cfgs["t34_full_base_rk15"]

            def _rank_t34(r: Mapping[str, Any]) -> list[dict[str, Any]]:
                prom_fb = (
                    LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA_pure"], R35.T15_ARMA_POLICY, top_k=R35.CUT)
                    if (r["is_promoted"] and r["novels"])
                    else list(r["known_rows"][:R35.CUT])
                )
                return BSA.allocate_from_posteriors(
                    r["known_rows"], r["p_known"],
                    novel_rows=r["novels"], p_novel=r["p_novel"],
                    vouched_rows=r["vouched_rows"], p_vouched=r["p_vouched"],
                    promoted_fallback_rows=prom_fb if r["is_promoted"] else None,
                    config=cfg_rk15, top_k=R35.CUT,
                )

            t34_res = R35.write_dev04_and_judge(
                pre_t33_d, mode=mode, run_tag="t34_full_base_rk15",
                rank_fn=_rank_t34,
                base_a_dir=base_res["dir_a"], base_b_dir=base_res["dir_b"], run_judge=True,
            )
        finally:
            R35.WORK_DIR, R35.RES_DIR = orig_w, orig_r

        jt_vs_0492 = R35.compute_timstof_joint_ci(t34_res["mrr_a"], t34_res["mrr_b"], base_res["mrr_a"], base_res["mrr_b"])
        jt_vs_t33 = R35.compute_timstof_joint_ci(t34_res["mrr_a"], t34_res["mrr_b"], t33_res["mrr_a"], t33_res["mrr_b"])
        pa_diffs = [t34_res["mrr_a"][p] - t33_res["mrr_a"][p] for p in prom_a_pairs if p in t34_res["mrr_a"] and p in t33_res["mrr_a"]]
        pb_diffs = [t34_res["mrr_b"][p] - t33_res["mrr_b"][p] for p in prom_b_pairs if p in t34_res["mrr_b"] and p in t33_res["mrr_b"]]
        # PubChem-only truth subset on dev04 Cond A (truth key is unannotated in flags_by_key)
        pub_only_pairs = [
            (ds_k, mid)
            for (ds_k, mid), meta in univ["mol_meta"].items()
            if not any(BAC._is_key_annotated(str(tk), univ["flags_by_key"], masked_keys=None) for tk in meta["truth_keys"])
            and (ds_k, mid) in t34_res["mrr_a"]
            and (ds_k, mid) in base_res["mrr_a"]
        ]
        pub_vs_0492 = {
            "n": len(pub_only_pairs),
            "cand": round(float(np.mean([t34_res["mrr_a"][p] for p in pub_only_pairs])), 6) if pub_only_pairs else 0.0,
            "base": round(float(np.mean([base_res["mrr_a"][p] for p in pub_only_pairs])), 6) if pub_only_pairs else 0.0,
            "delta": round(float(np.mean([t34_res["mrr_a"][p] - base_res["mrr_a"][p] for p in pub_only_pairs])), 6) if pub_only_pairs else 0.0,
        }
        pub_vs_t33 = {
            "n": len(pub_only_pairs),
            "cand": round(float(np.mean([t34_res["mrr_a"][p] for p in pub_only_pairs])), 6) if pub_only_pairs else 0.0,
            "base": round(float(np.mean([t33_res["mrr_a"][p] for p in pub_only_pairs])), 6) if pub_only_pairs else 0.0,
            "delta": round(float(np.mean([t34_res["mrr_a"][p] - t33_res["mrr_a"][p] for p in pub_only_pairs])), 6) if pub_only_pairs else 0.0,
        }
        dev04_out[mode] = {
            "judge_lao_verdict": t34_res["report"].get("verdict") if t34_res["report"] else None,
            "judge_lao_reasons": t34_res["report"].get("reasons", []) if t34_res["report"] else [],
            "judge_lao_json": t34_res["json_path"],
            "timstof_joint_vs_0492": jt_vs_0492,
            "timstof_joint_vs_t33": jt_vs_t33,
            "np_0_4_condA_vs_0492": _ds_mean_delta(t34_res["mrr_a"], base_res["mrr_a"], "public_natural_products"),
            "np_0_4_condA_vs_t33": _ds_mean_delta(t34_res["mrr_a"], t33_res["mrr_a"], "public_natural_products"),
            "enveda_condA_vs_0492": _ds_mean_delta(t34_res["mrr_a"], base_res["mrr_a"], "enveda_natural_products"),
            "timsbench_condA_vs_0492": _ds_mean_delta(t34_res["mrr_a"], base_res["mrr_a"], "timsbench_plant_standards"),
            "dev_pubchem_only_condA_vs_0492": pub_vs_0492,
            "dev_pubchem_only_condA_vs_t33": pub_vs_t33,
            "promoted_condA_vs_t33": {
                "n": len(pa_diffs),
                "better": sum(1 for d in pa_diffs if d > 1e-12),
                "worse": sum(1 for d in pa_diffs if d < -1e-12),
                "mean_delta": round(float(np.mean(pa_diffs)), 6) if pa_diffs else 0.0,
            },
            "promoted_condB_vs_t33": {
                "n": len(pb_diffs),
                "better": sum(1 for d in pb_diffs if d > 1e-12),
                "worse": sum(1 for d in pb_diffs if d < -1e-12),
                "mean_delta": round(float(np.mean(pb_diffs)), 6) if pb_diffs else 0.0,
            },
        }
        _log(
            f"dev04 [{mode:5s}] T34_base_rk15 | judge={dev04_out[mode]['judge_lao_verdict']} {dev04_out[mode]['judge_lao_reasons']} "
            f"| timsTOF vs 0.492={jt_vs_0492['joint']} | vs T33={jt_vs_t33['joint']} "
            f"| promA vs T33: +{dev04_out[mode]['promoted_condA_vs_t33']['better']}/-{dev04_out[mode]['promoted_condA_vs_t33']['worse']} "
            f"| promB vs T33: +{dev04_out[mode]['promoted_condB_vs_t33']['better']}/-{dev04_out[mode]['promoted_condB_vs_t33']['worse']}"
        )

    out_rep = {
        "schema_version": "w14_t34_phase1_oof/v1",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "casmi_files_read": int(bs_ctx.casmi_files_read),
        "sealed_1_3_reads": 0,
        "p_shipped_used_in_t35": False,
        "oof_head_auroc": oof_head_auroc,
        "dev_2_3": dev23_out,
        "dev04": dev04_out,
    }
    out_path = RES_DIR / "t34_phase1_oof_report.json"
    out_path.write_text(json.dumps(out_rep, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote T34 Phase 1 OOF report to {out_path} in {time.time()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
