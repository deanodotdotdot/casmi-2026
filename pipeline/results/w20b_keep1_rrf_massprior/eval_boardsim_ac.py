#!/usr/bin/env python3
"""Coupled Post-BDN `boardsim_ac dev_2_3` (`m7_probes` 20x400 + strict 5-fold cluster-disjoint nested OOF
+ 5-seed shuffled-spectrum null controls) for Wave 20B (`w20b-keep1-rrf-massprior`).

Evaluates Arms A, B (KEEP1 & FULL), C, and Combos A+B on top of BOTH `0.501` (`w18_0500_lse_fiora_v2`)
and `w18e` (`0.501 + post-BDN KEEP1 IDF w=0.35`), verifying exact `1e-12` baseline parity vs
`pipeline/results/w18e_keep1_idf/eval_keep1_idf_boardsim.json`.

Zero CASMI / sealed_1_3 / final_slice_t1 reads. Zero GPU compute.
Writes: `pipeline/results/w20b_keep1_rrf_massprior/boardsim_dev23_report.json`
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from data_loader import (
    M7_PROBES_JSON,
    SHARED_BS_CACHE_DIR,
    W18E_REF_BS_JSON,
    compute_ppm_features_from_scans,
    load_dev04_bundle,
)
from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import idf_modcos_ana as IMA
from pipeline.isomer_rank import score as rank_score
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.paths import INPUTS
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest

OUT_DIR = Path(__file__).resolve().parent
_BS_GLOBAL: dict[str, Any] = {}


def _zloc(x: np.ndarray) -> np.ndarray:
    fin = np.isfinite(x)
    if fin.sum() < 2:
        return np.zeros(len(x), dtype=np.float64)
    v = x[fin]
    sd = float(v.std())
    if sd < 1e-12:
        return np.zeros(len(x), dtype=np.float64)
    out = np.zeros(len(x), dtype=np.float64)
    out[fin] = (v - float(v.mean())) / sd
    return out


def _rrfloc(x: np.ndarray, k_rrf: float = 10.0) -> np.ndarray:
    out = np.zeros(len(x), dtype=np.float64)
    fin = np.flatnonzero(np.isfinite(x))
    if len(fin) < 2:
        return out
    o = fin[np.argsort(-x[fin], kind="mergesort")]
    out[o] = 1.0 / (float(k_rrf) + np.arange(1, len(o) + 1, dtype=np.float64))
    return out


def _assign_cluster_folds(clusters: Sequence[str], n_folds: int = 5) -> np.ndarray:
    fold_by_c: dict[str, int] = {}
    for cid in sorted(set(clusters)):
        h = hashlib.sha256(str(cid).encode("utf-8")).digest()
        fold_by_c[cid] = int.from_bytes(h[:4], "little") % int(n_folds)
    return np.array([fold_by_c[c] for c in clusters], dtype=np.int64)


def _weighted_delta(m_cand: np.ndarray, m_base: np.ndarray, strata: np.ndarray, weights: Mapping[str, float]) -> float:
    tot = 0.0
    for st, w in weights.items():
        msk = strata == st
        if msk.any():
            tot += float(w) * float(np.mean(m_cand[msk] - m_base[msk]))
    return tot


def _weighted_cluster_bootstrap(
    m_cand: np.ndarray,
    m_base: np.ndarray,
    clusters: Sequence[str],
    strata: np.ndarray,
    weights: Mapping[str, float],
    *,
    n_boot: int = 2000,
    seed: int = BAC.BASE_SEED,
) -> dict[str, Any]:
    """Exact stratified molecule-cluster paired bootstrap matching `BAC.compute_expected_board_mrr`."""
    # Group observations by unique cluster (each cluster may appear in multiple strata across boards)
    cl_list = list(clusters)
    uniq_cl = sorted(set(cl_list))
    cl_to_i = {c: i for i, c in enumerate(uniq_cl)}
    c_idx = np.array([cl_to_i[c] for c in cl_list], dtype=np.int64)
    n_c = len(uniq_cl)

    st_names = list(BAC.STRATA)
    n_st = len(st_names)
    st_w = np.array([float(weights[s]) for s in st_names], dtype=np.float64)
    # Per-(cluster, stratum) counts and diff sums
    cnt_cs = np.zeros((n_c, n_st), dtype=np.float64)
    dif_cs = np.zeros((n_c, n_st), dtype=np.float64)
    cand_cs = np.zeros((n_c, n_st), dtype=np.float64)
    base_cs = np.zeros((n_c, n_st), dtype=np.float64)
    diff = m_cand - m_base
    for j, st in enumerate(st_names):
        m = strata == st
        if m.any():
            ci = c_idx[m]
            np.add.at(cnt_cs[:, j], ci, 1.0)
            np.add.at(dif_cs[:, j], ci, diff[m])
            np.add.at(cand_cs[:, j], ci, m_cand[m])
            np.add.at(base_cs[:, j], ci, m_base[m])

    tot_cnt = np.maximum(cnt_cs.sum(axis=0), 1.0)
    mean_cand = float(np.sum(st_w * (cand_cs.sum(axis=0) / tot_cnt)))
    mean_base = float(np.sum(st_w * (base_cs.sum(axis=0) / tot_cnt)))
    point = float(np.sum(st_w * (dif_cs.sum(axis=0) / tot_cnt)))

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        draw = rng.integers(0, n_c, size=n_c)
        c_sum = np.maximum(cnt_cs[draw].sum(axis=0), 1.0)
        d_sum = dif_cs[draw].sum(axis=0)
        boot[bi] = float(np.sum(st_w * (d_sum / c_sum)))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean_cand": mean_cand,
        "mean_base": mean_base,
        "delta": point,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "ci_positive": bool(lo > 0.0),
        "n_obs": int(len(m_cand)),
        "n_clusters": int(n_c),
    }


def _top1_metrics(m_cand: np.ndarray, m_base: np.ndarray, strata: np.ndarray) -> dict[str, Any]:
    b1 = m_base >= 0.999999
    c1 = m_cand >= 0.999999
    out = {
        "all": {
            "H_top1": float(np.mean(b1 & (~c1))),
            "G_top1": float(np.mean((~b1) & c1)),
            "H_cnt": int(np.sum(b1 & (~c1))),
            "G_cnt": int(np.sum((~b1) & c1)),
        }
    }
    for st in BAC.STRATA:
        m = strata == st
        if m.any():
            out[st] = {
                "H_top1": float(np.mean(b1[m] & (~c1[m]))),
                "G_top1": float(np.mean((~b1[m]) & c1[m])),
                "H_cnt": int(np.sum(b1[m] & (~c1[m]))),
                "G_cnt": int(np.sum((~b1[m]) & c1[m])),
            }
    return out


def _run_boardsim_nested_oof(
    base_res: dict[str, Any],
    cand_results: Mapping[str, dict[str, Any]],
    *,
    m7_weights: Mapping[str, float],
    def_weights: Mapping[str, float],
    c2a_floor: float = -0.0010,
) -> dict[str, Any]:
    """Strict 5-fold cluster-disjoint nested OOF on `boardsim_ac dev_2_3` maximizing `m7_probes`."""
    m_base = base_res["_mrr_flat"]
    strata = base_res["_strata_flat"]
    clusters = base_res["_clusters_flat"]
    folds = _assign_cluster_folds(clusters, n_folds=5)

    cfg_names = ["__OFF__"] + list(cand_results.keys())
    m_oof = m_base.copy()
    chosen_by_fold: dict[str, str] = {}

    for f in range(5):
        tr = folds != f
        va = folds == f
        best_name = "__OFF__"
        best_gain = 0.0
        for cname in cfg_names:
            m_c = m_base if cname == "__OFF__" else cand_results[cname]["_mrr_flat"]
            m_c2a = tr & (strata == "Class2A_coconut")
            if m_c2a.any() and float(np.mean(m_c[m_c2a] - m_base[m_c2a])) < c2a_floor - 1e-12:
                continue
            g = _weighted_delta(m_c[tr], m_base[tr], strata[tr], m7_weights)
            if g > best_gain + 1e-12:
                best_gain = g
                best_name = cname
        chosen_by_fold[str(f)] = best_name
        if best_name != "__OFF__":
            m_oof[va] = cand_results[best_name]["_mrr_flat"][va]

    m7_cmp = _weighted_cluster_bootstrap(m_oof, m_base, clusters, strata, m7_weights)
    def_cmp = _weighted_cluster_bootstrap(m_oof, m_base, clusters, strata, def_weights)
    by_st = {}
    for idx, st in enumerate(BAC.STRATA):
        m = strata == st
        sub_c = [clusters[i] for i in np.flatnonzero(m)]
        by_st[st] = BAC.molecule_cluster_paired_bootstrap(m_oof[m], m_base[m], sub_c, n_boot=2000, seed=BAC.BASE_SEED + 100 + idx)
    counts = Counter(chosen_by_fold.values())
    return {
        "chosen_by_fold": chosen_by_fold,
        "consensus": counts.most_common(1)[0][0],
        "consensus_count": int(counts.most_common(1)[0][1]),
        "m7_probes": m7_cmp,
        "default": def_cmp,
        "by_stratum": by_st,
        "top1": _top1_metrics(m_oof, m_base, strata),
    }


def _worker_eval(arm_spec: dict[str, Any]):
    t_a = time.monotonic()
    sh = _BS_GLOBAL
    arm_name = arm_spec["name"]
    use_w18e = bool(arm_spec["use_w18e"])
    arm_a_cfg = arm_spec.get("arm_a")
    arm_b_cfg = arm_spec.get("arm_b")
    arm_c_cfg = arm_spec.get("arm_c")
    null_seed = arm_spec.get("null_seed")

    bctx = sh["bctx"]
    boards = sh["boards"]
    spec_now13 = sh["spec_now13"]
    bdn_pairs = sh["bdn_pairs"]
    orig_prep = sh["orig_prep"]
    orig_bdn = BDN.apply_batch_delta_network
    base_prep_cache = sh["base_prep_cache"]
    lut_fiora = sh["lut_fiora"]
    prior_lut_w18e = sh["prior_lut_w18e"]
    pot_nr_lut = sh["pot_nr_lut"]
    pot_tw_lut = sh["pot_tw_lut"]
    sig_luts = sh["sig_luts"]
    ppm_fk_luts = sh["ppm_fk_luts"]
    ana_gstd = sh["ana_gstd"]
    raw_ana_gstd = sh["raw_ana_gstd"]
    sanpier_mols = sh["sanpier_mols"]

    arm_cache: dict = {}
    cur_stratum: dict[str, str] = {}
    live_prior_map: dict[str, dict[str, float]] = {}
    rng = np.random.default_rng(int(null_seed)) if null_seed is not None else None

    def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        tag = f"{ds}:{mid}"
        cur_stratum[tag] = str(stratum)
        k = (str(ds), str(mid), str(stratum))
        hit = arm_cache.get(k)
        if hit is not None:
            df_h, excl_h = hit
            if not df_h.empty:
                live_prior_map[tag] = dict(zip(df_h["key"].astype(str), df_h["prior"].to_numpy(dtype=np.float64)))
            return hit
        df0, excl = base_prep_cache[k]
        mb = lut_fiora.get((str(ds), str(mid)))
        if df0.empty or not mb:
            arm_cache[k] = (df0, excl)
            if not df0.empty:
                live_prior_map[tag] = dict(zip(df0["key"].astype(str), df0["prior"].to_numpy(dtype=np.float64)))
            return df0, excl
        sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            arm_cache[k] = (df0, excl)
            live_prior_map[tag] = dict(zip(df0["key"].astype(str), df0["prior"].to_numpy(dtype=np.float64)))
            return df0, excl
        ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
        sp_b = df0["sp_all"].to_numpy(dtype=np.float64).copy()
        tot_b = df0["tot_base"].to_numpy(dtype=np.float64).copy()
        for j, kk in enumerate(ks_l):
            if kk in mb:
                v = mb[kk]
                idx = sl_idx[j]
                tot_b[idx] += v - sp_b[idx]
                sp_b[idx] = v
        df = df0.copy()
        df["sp_all"] = sp_b
        df["tot_base"] = tot_b
        df["sp_plus_f"] = sp_b + df["formula"].to_numpy(dtype=np.float64)
        arm_cache[k] = (df, excl)
        live_prior_map[tag] = dict(zip(df["key"].astype(str), df["prior"].to_numpy(dtype=np.float64)))
        return df, excl

    def _apply_w18e_step(tot_in, mol_arr, n_mol, mol_ids, frank, keys, order_m, bounds):
        tot_out = tot_in.copy()
        for mi in range(n_mol):
            rows = order_m[bounds[mi]:bounds[mi + 1]]
            if len(rows) < 2:
                continue
            mid_tag = str(mol_ids[mi])
            ds_s, mid_s = mid_tag.split(":", 1)
            st = cur_stratum.get(mid_tag, "")
            mm = (pot_tw_lut if st == "Class1_twins" else pot_nr_lut).get((ds_s, mid_s))
            pm = prior_lut_w18e.get((ds_s, mid_s))
            if not mm or not pm:
                continue
            rk = keys[rows]
            sl_local = [j for j, kk in enumerate(rk) if str(kk) in pm]
            if len(sl_local) < 2:
                continue
            sl_rows = rows[np.asarray(sl_local, dtype=np.int64)]
            pot_s = np.zeros(len(sl_rows), dtype=np.float64)
            cov_s = np.zeros(len(sl_rows), dtype=bool)
            pr_s = np.zeros(len(sl_rows), dtype=np.float64)
            for j, r in enumerate(sl_rows):
                ks = str(keys[r])
                pr_s[j] = pm[ks]
                pv = mm.get(ks)
                if pv is not None:
                    pot_s[j] = pv
                    cov_s[j] = True
            if not cov_s.any():
                continue
            tb_sl = tot_in[sl_rows]
            sp_base = np.nan_to_num(tb_sl, nan=0.0) - pr_s
            sp_new, _ = PS.blend(sp_base, np.where(cov_s, pot_s, 0.0), np.zeros(len(sl_rows), dtype=np.int64), 0.35, mode="raw", covered=cov_s)
            tc_sl = tb_sl + (sp_new - sp_base)
            proj, _ = IMA.apply_keep1_projection(tb_sl, tc_sl, frank[sl_rows], row_order=sl_rows)
            tot_out[sl_rows] = proj
        return tot_out

    def _apply_arm_b_step(tot_in, mol_arr, n_mol, mol_ids, frank, fkey, lib_sim, lib_cut, order_m, bounds, cfg):
        tot_out = tot_in.copy()
        form = cfg["form"]
        w_ppm = float(cfg["w_ppm"])
        keep1 = bool(cfg["keep1"])
        ppm_lut = ppm_fk_luts[form]
        for mi in range(n_mol):
            rows = order_m[bounds[mi]:bounds[mi + 1]]
            if len(rows) < 2:
                continue
            if lib_sim is not None:
                lv = lib_sim[rows]
                cv = lib_cut[rows] if np.ndim(lib_cut) > 0 else float(lib_cut)
                if (np.isfinite(lv) & (lv >= cv)).any():
                    continue
            mid_tag = str(mol_ids[mi])
            ds_s, mid_s = mid_tag.split(":", 1)
            fmap = ppm_lut.get((ds_s, mid_s))
            if not fmap:
                continue
            fks = fkey[rows]
            pv = np.array([fmap.get(int(fk), 0.0) for fk in fks], dtype=np.float64)
            if not np.any(pv != 0.0):
                continue
            if rng is not None:
                u_fk, u_first, u_inv = np.unique(fks, return_index=True, return_inverse=True)
                if len(u_fk) > 1:
                    pv = pv[u_first][rng.permutation(len(u_fk))][u_inv]
            tc = tot_in[rows] + w_ppm * pv
            if keep1:
                proj, _ = IMA.apply_keep1_projection(tot_in[rows], tc, frank[rows], row_order=rows)
                tot_out[rows] = proj
            else:
                tot_out[rows] = tc
        return tot_out

    def _apply_arm_a_step(tot_in, mol_arr, n_mol, mol_ids, frank, keys, fkey, lib_sim, lib_cut, order_m, bounds, cfg):
        tot_out = tot_in.copy()
        gname = cfg["group"]
        w_rrf = float(cfg["w_rrf"])
        w_blend = float(cfg["w_blend"])
        scope = cfg.get("scope", "all_sl")
        for mi in range(n_mol):
            rows = order_m[bounds[mi]:bounds[mi + 1]]
            if len(rows) < 2:
                continue
            if lib_sim is not None:
                lv = lib_sim[rows]
                cv = lib_cut[rows] if np.ndim(lib_cut) > 0 else float(lib_cut)
                if (np.isfinite(lv) & (lv >= cv)).any():
                    continue
                if np.nanmax(np.where(np.isfinite(lv), lv, 0.0)) >= 0.80:
                    continue
            mid_tag = str(mol_ids[mi])
            ds_s, mid_s = mid_tag.split(":", 1)
            st = cur_stratum.get(mid_tag, "")
            pair = (ds_s, mid_s)
            pm = prior_lut_w18e.get(pair)
            if not pm:
                continue
            rk = keys[rows]
            sl_local = [j for j, kk in enumerate(rk) if str(kk) in pm]
            if len(sl_local) < 2:
                continue
            sl_rows = rows[np.asarray(sl_local, dtype=np.int64)]
            sl_ks = [str(keys[r]) for r in sl_rows]
            n_loc = len(sl_rows)
            lpm = live_prior_map.get(mid_tag) or pm
            pr_s = np.array([lpm.get(ks, pm[ks]) for ks in sl_ks], dtype=np.float64)

            idf_key = "idf_twins" if st == "Class1_twins" else "idf_noref"
            if gname == "S_all9":
                cols = ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2", "w13_comb", "anacross", idf_key, "ens4", "frag_loss")
            elif gname == "S_noidf8":
                cols = ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2", "w13_comb", "anacross", "ens4", "frag_loss")
            elif gname == "S_neural6":
                cols = ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "anacross", "ens4")
            else:
                raise ValueError(gname)

            z_acc = np.zeros(n_loc, dtype=np.float64)
            r_acc = np.zeros(n_loc, dtype=np.float64)
            cnt = np.zeros(n_loc, dtype=np.float64)
            for c in cols:
                cm = sig_luts[c].get(pair)
                if not cm:
                    continue
                v = np.array([cm.get(ks, np.nan) for ks in sl_ks], dtype=np.float64)
                fin = np.isfinite(v)
                if fin.sum() < 2:
                    continue
                if c == "anacross":
                    zv = np.where(fin, v / ana_gstd, 0.0)
                elif c in ("idf_noref", "idf_twins"):
                    zv = np.where(fin, v, 0.0)
                elif c == "raw_ana":
                    zv = np.where(fin, v / raw_ana_gstd, 0.0)
                else:
                    zv = _zloc(v)
                z_acc[fin] += zv[fin]
                if w_rrf > 0.0:
                    r_acc[fin] += _zloc(_rrfloc(v, 10.0))[fin]
                cnt[fin] += 1.0
            has_any = cnt > 0
            if not has_any.any():
                continue
            zm = np.where(has_any, z_acc / np.maximum(cnt, 1.0), 0.0)
            if w_rrf > 0.0:
                rm = np.where(has_any, r_acc / np.maximum(cnt, 1.0), 0.0)
                p_vec = (1.0 - w_rrf) * zm + w_rrf * rm
            else:
                p_vec = zm
            if rng is not None:
                p_shuf = rng.permutation(n_loc)
                p_vec = p_vec[p_shuf]
                has_any = has_any[p_shuf]

            tb_sl = tot_in[sl_rows]
            sp_base = np.nan_to_num(tb_sl, nan=0.0) - pr_s
            sp_new, _ = PS.blend(sp_base, np.where(has_any, p_vec, 0.0), np.zeros(n_loc, dtype=np.int64), w_blend, mode="raw", covered=has_any)
            tc_sl = tb_sl + (sp_new - sp_base)

            if scope == "all_sl":
                proj, _ = IMA.apply_keep1_projection(tb_sl, tc_sl, frank[sl_rows], row_order=sl_rows)
                tot_out[sl_rows] = proj
            else:
                perm = np.lexsort((sl_rows, frank[sl_rows], -np.nan_to_num(tb_sl, nan=-1e9)))
                if len(perm) < 3:
                    continue
                r1_fk = int(fkey[sl_rows[perm[0]]])
                r2_25 = perm[1:min(25, len(perm))]
                if scope == "sameF_r2_25":
                    r2_25 = np.array([p for p in r2_25 if int(fkey[sl_rows[p]]) == r1_fk], dtype=np.int64)
                if len(r2_25) < 2:
                    continue
                sel_rows = sl_rows[r2_25]
                base_vals_sorted = tot_in[sel_rows].copy()
                ord_new = np.lexsort((sel_rows, frank[sel_rows], -np.nan_to_num(tc_sl[r2_25], nan=-1e9)))
                tot_out[sel_rows[ord_new]] = base_vals_sorted
        return tot_out

    def _apply_arm_c_step(tot_in, mol_arr, n_mol, mol_ids, frank, keys, fkey, lib_sim, lib_cut, order_m, bounds, cfg):
        tot_out = tot_in.copy()
        fname = cfg["fam"]
        tau = float(cfg["tau"])
        max_pgap = float(cfg["max_pgap"])
        subset = cfg.get("subset", "all")
        fam_map = {
            "7fam_all_idf": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "anacross", "ens4", "IDF"),
            "6fam_all": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "anacross", "ens4"),
            "5fam_no_ana": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "ens4"),
            "4fam_fwd_only": ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2"),
        }
        for mi in range(n_mol):
            rows = order_m[bounds[mi]:bounds[mi + 1]]
            if len(rows) < 2:
                continue
            if lib_sim is not None:
                lv = lib_sim[rows]
                cv = lib_cut[rows] if np.ndim(lib_cut) > 0 else float(lib_cut)
                if (np.isfinite(lv) & (lv >= cv)).any():
                    continue
                if np.nanmax(np.where(np.isfinite(lv), lv, 0.0)) >= 0.80:
                    continue
            mid_tag = str(mol_ids[mi])
            ds_s, mid_s = mid_tag.split(":", 1)
            pair = (ds_s, mid_s)
            if subset == "sanpier" and pair not in sanpier_mols:
                continue
            st = cur_stratum.get(mid_tag, "")
            pm = prior_lut_w18e.get(pair)
            if not pm:
                continue
            rk = keys[rows]
            sl_local = [j for j, kk in enumerate(rk) if str(kk) in pm]
            if len(sl_local) < 2:
                continue
            sl_rows = rows[np.asarray(sl_local, dtype=np.int64)]
            sl_ks = [str(keys[r]) for r in sl_rows]
            lpm = live_prior_map.get(mid_tag) or pm
            # Exact annotation tier respecting Class 2B masking!
            masked_keys = bctx.mol_info[pair]["truth_keys"] if st == "Class2B_unannot" else None
            ann_arr = np.array([BAC._is_key_annotated(ks, bctx.flags_by_key, masked_keys=masked_keys) for ks in sl_ks], dtype=bool)
            tb_sl = tot_in[sl_rows]
            perm = np.lexsort((sl_rows, frank[sl_rows], -np.nan_to_num(tb_sl, nan=-1e9)))
            top = perm[:min(10, len(perm))]
            r1_loc = int(top[0])
            r1_row = int(sl_rows[r1_loc])
            r1_fk = int(fkey[r1_row])
            r1_ann = bool(ann_arr[r1_loc])
            r1_pr = float(lpm.get(sl_ks[r1_loc], pm[sl_ks[r1_loc]]))

            idf_key = "idf_twins" if st == "Class1_twins" else "idf_noref"
            fcols = [idf_key if c == "IDF" else c for c in fam_map[fname]]
            rawfams = []
            for c in fcols:
                cm = sig_luts[c].get(pair)
                arr = np.array([cm.get(ks, np.nan) if cm else np.nan for ks in sl_ks], dtype=np.float64)
                rawfams.append(arr)
            if rng is not None:
                p_shuf = rng.permutation(len(sl_ks))
                rawfams = [rf[p_shuf] for rf in rawfams]
            zfams = [_zloc(rf) for rf in rawfams]

            best_c_loc = None
            best_mm = -1e9
            for rnk_idx in range(1, len(top)):
                c_loc = int(top[rnk_idx])
                c_row = int(sl_rows[c_loc])
                if int(fkey[c_row]) != r1_fk or bool(ann_arr[c_loc]) != r1_ann:
                    continue
                c_pr = float(lpm.get(sl_ks[c_loc], pm[sl_ks[c_loc]]))
                if (r1_pr - c_pr) > max_pgap:
                    continue
                ok = True
                mm = 1e9
                for rf, zf in zip(rawfams, zfams):
                    if not (np.isfinite(rf[c_loc]) and np.isfinite(rf[r1_loc])):
                        ok = False
                        break
                    m = float(zf[c_loc] - zf[r1_loc])
                    if m < tau:
                        ok = False
                        break
                    if m < mm:
                        mm = m
                if ok and mm > best_mm:
                    best_mm = mm
                    best_c_loc = c_loc
            if best_c_loc is not None:
                c_row = int(sl_rows[best_c_loc])
                tot_out[c_row] = float(tot_in[r1_row]) + max(1e-3, 1e-5 * abs(float(tot_in[r1_row])))
        return tot_out

    def wrapped_bdn(*, mol_arr, n_mol, mol_ids, tot, frank, keys, smiles, formula_key, spectra, lib_sim, lib_cut, batch_ids, config, precomputed_batch_pairs):
        tot_cur, info = orig_bdn(
            mol_arr=mol_arr, n_mol=n_mol, mol_ids=mol_ids, tot=tot, frank=frank, keys=keys,
            smiles=smiles, formula_key=formula_key, spectra=spectra, lib_sim=lib_sim, lib_cut=lib_cut,
            batch_ids=batch_ids, config=config, precomputed_batch_pairs=precomputed_batch_pairs,
        )
        if not (use_w18e or arm_a_cfg or arm_b_cfg or arm_c_cfg):
            return tot_cur, info
        order_m = np.argsort(mol_arr, kind="mergesort")
        bounds = np.searchsorted(mol_arr[order_m], np.arange(n_mol + 1))
        if use_w18e:
            tot_cur = _apply_w18e_step(tot_cur, mol_arr, n_mol, mol_ids, frank, keys, order_m, bounds)
        if arm_b_cfg is not None:
            tot_cur = _apply_arm_b_step(tot_cur, mol_arr, n_mol, mol_ids, frank, formula_key, lib_sim, lib_cut, order_m, bounds, arm_b_cfg)
        if arm_a_cfg is not None:
            tot_cur = _apply_arm_a_step(tot_cur, mol_arr, n_mol, mol_ids, frank, keys, formula_key, lib_sim, lib_cut, order_m, bounds, arm_a_cfg)
        if arm_c_cfg is not None:
            tot_cur = _apply_arm_c_step(tot_cur, mol_arr, n_mol, mol_ids, frank, keys, formula_key, lib_sim, lib_cut, order_m, bounds, arm_c_cfg)
        return tot_cur, info

    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = wrapped_prep
    BDN.apply_batch_delta_network = wrapped_bdn
    try:
        res = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name=arm_name), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        BDN.apply_batch_delta_network = orig_bdn
        bctx._prob_cache.clear()
    return arm_name, res, time.monotonic() - t_a


def main() -> int:
    t0 = time.monotonic()
    B = load_dev04_bundle(verify_ref=False)
    mols = B["mols"]
    sl_full = B["sl_full"]
    scans_df = B["scans_df"]
    signals = B["signals_sl"]
    idf_pots = B["idf_pots"]

    # Build boardsim context using shared read-only cache
    m7_data = json.loads(M7_PROBES_JSON.read_text())
    m7_weights = m7_data["weights"]
    def_weights = BAC.BOARD_WEIGHT_PRESETS["default"]
    weight_presets = {**BAC.BOARD_WEIGHT_PRESETS, "m7_probes": m7_weights}

    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=SHARED_BS_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )
    prim_pairs = set(bctx.mol_cands.keys())
    print(f"[{time.monotonic()-t0:.1f}s] BoardSimContext ready ({len(prim_pairs)} primary mols)", flush=True)

    # Build LUTs for primary pool molecules
    sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)

    def _build_lut(arr: np.ndarray, mask: np.ndarray | None = None) -> dict[tuple[str, str], dict[str, float]]:
        lk: dict[tuple[str, str], dict[str, float]] = {}
        tmp_df = sl_prim.assign(v=arr[sl_prim_idx])
        if mask is not None:
            tmp_df = tmp_df[mask[sl_prim_idx]]
        for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
        return lk

    lut_fiora = _build_lut(B["sp_fiora_base"])
    prior_lut_w18e = _build_lut(np.nan_to_num(sl_full["prior"].to_numpy(np.float64), nan=0.0))
    pot_nr_lut = _build_lut(idf_pots["noref"][0], idf_pots["noref"][1])
    pot_tw_lut = _build_lut(idf_pots["twins"][0], idf_pots["twins"][1])

    sig_luts = {
        k: _build_lut(signals[k], np.isfinite(signals[k]))
        for k in ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2", "w13_comb", "anacross", "idf_noref", "idf_twins", "ens4", "frag_loss", "raw_ana")
    }
    ana_gstd = float(np.nanstd(signals["anacross"][np.isfinite(signals["anacross"])]))
    raw_ana_gstd = float(np.nanstd(signals["raw_ana"][np.isfinite(signals["raw_ana"])]))

    # Compute exact ppm penalty per unique (ds, mid, formula_key) across ALL candidates in bctx.mol_cands!
    mid_to_mol_idx = dict(zip(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)), mols["mol_idx"].to_numpy(np.int64)))
    has_neg = mols["has_neg"].to_numpy(dtype=bool)
    has_pos = mols["has_pos"].to_numpy(dtype=bool)
    has_non_mh = mols["has_non_mh"].to_numpy(dtype=bool)
    mw = mols["neutral_mass"].to_numpy(dtype=np.float64)
    is_sp = (has_neg & (~has_pos)) | has_non_mh | (np.isfinite(mw) & (mw >= 450.0))
    sanpier_mols = {
        (str(d), str(m)) for d, m, flag in zip(mols["dataset"], mols["molecule_id"], is_sp) if flag
    }

    u_pairs, u_mids, u_fks = [], [], []
    for pair, cdf in bctx.mol_cands.items():
        mi = mid_to_mol_idx.get(pair)
        if mi is None:
            continue
        for fk in np.unique(cdf["formula_key"].to_numpy(dtype=np.uint64)):
            u_pairs.append(pair)
            u_mids.append(mi)
            u_fks.append(int(fk))
    u_mids_arr = np.array(u_mids, dtype=np.int64)
    u_fks_arr = np.array(u_fks, dtype=np.uint64)
    ppm_bs = compute_ppm_features_from_scans(scans_df, u_mids_arr, u_fks_arr, use_up_to_3_only=False)
    is_tt = ppm_bs["ppm_is_timstof"]
    pen_arrays = {
        "L1_off145_c8_tt": np.where(is_tt, -np.minimum(ppm_bs["ppm_abs_off145"], 8.0), 0.0),
        "L1_raw_c8_tt": np.where(is_tt, -np.minimum(ppm_bs["ppm_abs_raw"], 8.0), 0.0),
        "L1_cal_c8_tt": np.where(is_tt, -np.minimum(ppm_bs["ppm_abs_cal"], 8.0), 0.0),
        "StudentT_s2_tt": np.where(is_tt, -np.log1p((ppm_bs["ppm_abs_cal"] / 2.0) ** 2), 0.0),
        "Gauss_s275_tt": np.where(is_tt, ppm_bs["ppm_ll_s275"], 0.0),
    }
    ppm_fk_luts: dict[str, dict[tuple[str, str], dict[int, float]]] = {}
    for pname, parr in pen_arrays.items():
        mp_p: dict[tuple[str, str], dict[int, float]] = {}
        for pair, fk, val in zip(u_pairs, u_fks, parr):
            mp_p.setdefault(pair, {})[int(fk)] = float(val)
        ppm_fk_luts[pname] = mp_p

    # Pre-warm base_prep_cache & bdn_pairs once in parent (CoW shared!)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)
    bdn_pairs: dict = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2
    base_prep_cache: dict = {}

    def _cached_raw_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = base_prep_cache.get(k)
        if hit is not None:
            return hit
        val = orig_prep(c_ctx, ds, mid, stratum, spec_now13, tau_cluster=kw.get("tau_cluster"), same_murcko_dmw_da=kw.get("same_murcko_dmw_da"))
        base_prep_cache[k] = val
        return val

    BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
    try:
        BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()
    print(f"[{time.monotonic()-t0:.1f}s] Warmed base_prep_cache ({len(base_prep_cache)}) & bdn_pairs ({len(bdn_pairs)})", flush=True)

    # Define full evaluation slate
    arms: list[dict[str, Any]] = [
        {"name": "base_0501", "use_w18e": False},
        {"name": "base_w18e", "use_w18e": True},
        # Arm A on 0.501
        {"name": "A0501_S_all9_z_w0.30", "use_w18e": False, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.30, "scope": "all_sl"}},
        {"name": "A0501_S_all9_z_w0.45", "use_w18e": False, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.45, "scope": "all_sl"}},
        {"name": "A0501_S_neural6_z_w0.45", "use_w18e": False, "arm_a": {"group": "S_neural6", "w_rrf": 0.0, "w_blend": 0.45, "scope": "all_sl"}},
        {"name": "A0501_S_all9_rrf05_w0.30", "use_w18e": False, "arm_a": {"group": "S_all9", "w_rrf": 0.5, "w_blend": 0.30, "scope": "all_sl"}},
        {"name": "A0501_S_all9_sameF_w0.30", "use_w18e": False, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.30, "scope": "sameF_r2_25"}},
        # Arm A on w18e (nested OOF grid!)
        {"name": "Aw18e_S_all9_z_w0.15", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.15, "scope": "all_sl"}},
        {"name": "Aw18e_S_all9_z_w0.30", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.30, "scope": "all_sl"}},
        {"name": "Aw18e_S_all9_z_w0.45", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.45, "scope": "all_sl"}},
        {"name": "Aw18e_S_all9_rrf05_w0.30", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.5, "w_blend": 0.30, "scope": "all_sl"}},
        {"name": "Aw18e_S_all9_r2_25_w0.30", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.30, "scope": "r2_25"}},
        {"name": "Aw18e_S_all9_sameF_w0.30", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.30, "scope": "sameF_r2_25"}},
        {"name": "Aw18e_S_neural6_z_w0.30", "use_w18e": True, "arm_a": {"group": "S_neural6", "w_rrf": 0.0, "w_blend": 0.30, "scope": "all_sl"}},
        {"name": "Aw18e_S_noidf8_z_w0.30", "use_w18e": True, "arm_a": {"group": "S_noidf8", "w_rrf": 0.0, "w_blend": 0.30, "scope": "all_sl"}},
        # Arm B on 0.501
        {"name": "B0501_off145_c8_w1.5_FULL", "use_w18e": False, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 1.5, "keep1": False}},
        {"name": "B0501_off145_c8_w2.0_K1", "use_w18e": False, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 2.0, "keep1": True}},
        {"name": "B0501_raw_c8_w2.0_K1", "use_w18e": False, "arm_b": {"form": "L1_raw_c8_tt", "w_ppm": 2.0, "keep1": True}},
        {"name": "B0501_cal_c8_w1.5_FULL", "use_w18e": False, "arm_b": {"form": "L1_cal_c8_tt", "w_ppm": 1.5, "keep1": False}},
        # Arm B FULL on w18e (nested OOF grid!)
        {"name": "Bw18e_off145_c8_w0.5_FULL", "use_w18e": True, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 0.5, "keep1": False}},
        {"name": "Bw18e_off145_c8_w1.0_FULL", "use_w18e": True, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 1.0, "keep1": False}},
        {"name": "Bw18e_off145_c8_w1.5_FULL", "use_w18e": True, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 1.5, "keep1": False}},
        {"name": "Bw18e_off145_c8_w2.0_FULL", "use_w18e": True, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 2.0, "keep1": False}},
        {"name": "Bw18e_raw_c8_w1.5_FULL", "use_w18e": True, "arm_b": {"form": "L1_raw_c8_tt", "w_ppm": 1.5, "keep1": False}},
        {"name": "Bw18e_cal_c8_w1.5_FULL", "use_w18e": True, "arm_b": {"form": "L1_cal_c8_tt", "w_ppm": 1.5, "keep1": False}},
        {"name": "Bw18e_StuT_s2_w3.0_FULL", "use_w18e": True, "arm_b": {"form": "StudentT_s2_tt", "w_ppm": 3.0, "keep1": False}},
        {"name": "Bw18e_Gauss_s275_w2.0_FULL", "use_w18e": True, "arm_b": {"form": "Gauss_s275_tt", "w_ppm": 2.0, "keep1": False}},
        # Arm B KEEP1 on w18e (nested OOF grid!)
        {"name": "Bw18e_off145_c8_w1.0_K1", "use_w18e": True, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 1.0, "keep1": True}},
        {"name": "Bw18e_off145_c8_w1.5_K1", "use_w18e": True, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 1.5, "keep1": True}},
        {"name": "Bw18e_off145_c8_w2.0_K1", "use_w18e": True, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 2.0, "keep1": True}},
        {"name": "Bw18e_raw_c8_w1.5_K1", "use_w18e": True, "arm_b": {"form": "L1_raw_c8_tt", "w_ppm": 1.5, "keep1": True}},
        {"name": "Bw18e_raw_c8_w2.0_K1", "use_w18e": True, "arm_b": {"form": "L1_raw_c8_tt", "w_ppm": 2.0, "keep1": True}},
        {"name": "Bw18e_cal_c8_w2.0_K1", "use_w18e": True, "arm_b": {"form": "L1_cal_c8_tt", "w_ppm": 2.0, "keep1": True}},
        {"name": "Bw18e_StuT_s2_w3.0_K1", "use_w18e": True, "arm_b": {"form": "StudentT_s2_tt", "w_ppm": 3.0, "keep1": True}},
        # Arm C on w18e
        {"name": "Cw18e_7fam_t0.30_all", "use_w18e": True, "arm_c": {"fam": "7fam_all_idf", "tau": 0.30, "max_pgap": 999.0, "subset": "all"}},
        {"name": "Cw18e_5fam_t0.15_all", "use_w18e": True, "arm_c": {"fam": "5fam_no_ana", "tau": 0.15, "max_pgap": 999.0, "subset": "all"}},
        {"name": "Cw18e_4fam_t0.00_pg0.01_all", "use_w18e": True, "arm_c": {"fam": "4fam_fwd_only", "tau": 0.00, "max_pgap": 0.01, "subset": "all"}},
        {"name": "Cw18e_6fam_t0.00_pg1_sanpier", "use_w18e": True, "arm_c": {"fam": "6fam_all", "tau": 0.00, "max_pgap": 1.0, "subset": "sanpier"}},
        # Combos A+B
        {"name": "AB0501_all9_0.45__off145_1.5_FULL", "use_w18e": False, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.45, "scope": "all_sl"}, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 1.5, "keep1": False}},
        {"name": "AB0501_all9_0.45__off145_2.0_K1", "use_w18e": False, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.45, "scope": "all_sl"}, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 2.0, "keep1": True}},
        {"name": "ABw18e_all9_0.30__off145_1.5_FULL", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.30, "scope": "all_sl"}, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 1.5, "keep1": False}},
        {"name": "ABw18e_all9_0.30__off145_2.0_K1", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.30, "scope": "all_sl"}, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 2.0, "keep1": True}},
        {"name": "ABw18e_all9_0.30__raw_2.0_K1", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.30, "scope": "all_sl"}, "arm_b": {"form": "L1_raw_c8_tt", "w_ppm": 2.0, "keep1": True}},
        {"name": "ABw18e_all9_0.45__off145_1.5_FULL", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.45, "scope": "all_sl"}, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 1.5, "keep1": False}},
    ]
    # Add 5-seed null controls on boardsim_ac (base = w18e)
    for seed in (101, 202, 303, 404, 505):
        arms.append({"name": f"NULL_Aw18e_all9_0.30_s{seed}", "use_w18e": True, "arm_a": {"group": "S_all9", "w_rrf": 0.0, "w_blend": 0.30, "scope": "all_sl"}, "null_seed": seed})
        arms.append({"name": f"NULL_Bw18e_off145_1.5_FULL_s{seed}", "use_w18e": True, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 1.5, "keep1": False}, "null_seed": seed})
        arms.append({"name": f"NULL_Bw18e_off145_2.0_K1_s{seed}", "use_w18e": True, "arm_b": {"form": "L1_off145_c8_tt", "w_ppm": 2.0, "keep1": True}, "null_seed": seed})
        arms.append({"name": f"NULL_Cw18e_4fam_pg0.01_s{seed}", "use_w18e": True, "arm_c": {"fam": "4fam_fwd_only", "tau": 0.00, "max_pgap": 0.01, "subset": "all"}, "null_seed": seed})

    global _BS_GLOBAL
    _BS_GLOBAL = {
        "bctx": bctx, "boards": boards, "spec_now13": spec_now13, "bdn_pairs": bdn_pairs,
        "orig_prep": orig_prep, "base_prep_cache": base_prep_cache,
        "lut_fiora": lut_fiora, "prior_lut_w18e": prior_lut_w18e,
        "pot_nr_lut": pot_nr_lut, "pot_tw_lut": pot_tw_lut,
        "sig_luts": sig_luts, "ppm_fk_luts": ppm_fk_luts,
        "ana_gstd": ana_gstd, "raw_ana_gstd": raw_ana_gstd, "sanpier_mols": sanpier_mols,
    }

    n_proc = min(12, len(arms))
    print(f"[{time.monotonic()-t0:.1f}s] Dispatching {len(arms)} boardsim arms across {n_proc} workers...", flush=True)
    ctx_mp = mp.get_context("fork")
    res_by_arm: dict[str, dict[str, Any]] = {}
    done_n = 0
    with ctx_mp.Pool(processes=n_proc) as pool:
        for arm_name, res_a, sec_a in pool.imap_unordered(_worker_eval, arms):
            res_by_arm[arm_name] = res_a
            done_n += 1
            if done_n % 10 == 0 or done_n == len(arms):
                print(f"[{time.monotonic()-t0:.1f}s] Completed {done_n}/{len(arms)} arms (last={arm_name}, {sec_a:.1f}s)", flush=True)

    # Verify exact 1e-12 parity vs eval_keep1_idf_boardsim.json!
    r0501 = res_by_arm["base_0501"]
    rw18e = res_by_arm["base_w18e"]
    m7_verify = BAC.compute_expected_board_mrr(rw18e, r0501, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)["presets"]["m7_probes"]
    if W18E_REF_BS_JSON.is_file():
        ref_bs = json.loads(W18E_REF_BS_JSON.read_text())["vs_0500_lse_fiora_v2"]["m7_probes"]
        err_b = abs(m7_verify["mean_base"] - ref_bs["mean_base"])
        err_c = abs(m7_verify["mean_cand"] - ref_bs["mean_cand"])
        print(f"\n[PARITY CHECK] vs w18e_keep1_idf_boardsim.json: err_0501={err_b:.3e}, err_w18e={err_c:.3e} | w18e-0501={m7_verify['delta']:+.5f}", flush=True)
        if max(err_b, err_c) > 1e-12:
            raise AssertionError(f"boardsim baseline parity mismatch: {err_b:.3e}, {err_c:.3e}")

    def _summarize_pair(cand_res, base_res):
        cmp = BAC.compare_profiles(cand_res, base_res, n_boot=2000, seed=BAC.BASE_SEED)
        m7c = BAC.compute_expected_board_mrr(cand_res, base_res, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
        t1 = _top1_metrics(cand_res["_mrr_flat"], base_res["_mrr_flat"], base_res["_strata_flat"])
        return {"m7_probes": m7c["presets"]["m7_probes"], "default": m7c["presets"]["default"], "by_stratum": cmp["by_stratum"], "top1": t1}

    def _fmt_bs(label: str, s: dict[str, Any]) -> str:
        m7 = s["m7_probes"]
        bs = s["by_stratum"]
        t1 = s["top1"]["all"]
        return (
            f"  {label:38s} | m7={m7['delta']:+.5f}[{m7['ci_lo']:+.5f},{m7['ci_hi']:+.5f}](pos={str(m7['ci_positive']):5s}) | "
            f"C1={bs['Class1_twins']['delta']:+.4f} C2A={bs['Class2A_coconut']['delta']:+.4f} "
            f"C2B={bs['Class2B_unannot']['delta']:+.4f} C3A={bs['Class3A_1hop']['delta']:+.4f} C3B={bs['Class3B_cluster']['delta']:+.4f} | "
            f"H1={t1['H_top1']:.4f} G1={t1['G_top1']:.4f}"
        )

    report: dict[str, Any] = {
        "schema_version": "w20b_boardsim_dev23/v1",
        "split": "dev_2_3",
        "n_boards": 20,
        "board_size": 400,
        "parity_check": {
            "mean_0501": m7_verify["mean_base"],
            "mean_w18e": m7_verify["mean_cand"],
            "w18e_vs_0501_delta": m7_verify["delta"],
        },
        "vs_0501": {},
        "vs_w18e": {},
        "nested_oof_vs_w18e": {},
        "nested_oof_vs_0501": {},
        "null_controls_5seed_vs_w18e": {},
    }

    print("\n================ BOARDSIM_AC dev_2_3 PAIRED vs 0.501 (w18_0500_lse_fiora_v2) ================", flush=True)
    for a in arms:
        nm = a["name"]
        if nm.startswith(("base_w18e", "A0501_", "B0501_", "AB0501_")):
            s = _summarize_pair(res_by_arm[nm], r0501)
            report["vs_0501"][nm] = s
            print(_fmt_bs(nm, s), flush=True)

    print("\n================ BOARDSIM_AC dev_2_3 PAIRED vs w18e (0.501 + KEEP1 IDF w=0.35) ================", flush=True)
    for a in arms:
        nm = a["name"]
        if nm.startswith(("Aw18e_", "Bw18e_", "Cw18e_", "ABw18e_")):
            s = _summarize_pair(res_by_arm[nm], rw18e)
            report["vs_w18e"][nm] = s
            print(_fmt_bs(nm, s), flush=True)

    # Strict 5-fold cluster-disjoint nested OOF on boardsim_ac dev_2_3!
    print("\n================ STRICT 5-FOLD CLUSTER-DISJOINT NESTED OOF ON BOARDSIM_AC dev_2_3 ================", flush=True)
    oof_groups_w18e = {
        "ArmA_vs_w18e": [a["name"] for a in arms if a["name"].startswith("Aw18e_")],
        "ArmB_FULL_vs_w18e": [a["name"] for a in arms if a["name"].startswith("Bw18e_") and a["name"].endswith("_FULL")],
        "ArmB_KEEP1_vs_w18e": [a["name"] for a in arms if a["name"].startswith("Bw18e_") and a["name"].endswith("_K1")],
        "ArmB_ALL_vs_w18e": [a["name"] for a in arms if a["name"].startswith("Bw18e_")],
        "ArmC_vs_w18e": [a["name"] for a in arms if a["name"].startswith("Cw18e_")],
        "Combo_AB_vs_w18e": [a["name"] for a in arms if a["name"].startswith("ABw18e_")],
    }
    for gname, gkeys in oof_groups_w18e.items():
        oof_g = _run_boardsim_nested_oof(rw18e, {k: res_by_arm[k] for k in gkeys}, m7_weights=m7_weights, def_weights=def_weights)
        report["nested_oof_vs_w18e"][gname] = oof_g
        print(f"  [OOF {gname}] chosen={oof_g['chosen_by_fold']}", flush=True)
        print(_fmt_bs(f"  OOF:{gname}", oof_g), flush=True)

    oof_groups_0501 = {
        "ArmA_vs_0501": [a["name"] for a in arms if a["name"].startswith("A0501_")],
        "ArmB_vs_0501": [a["name"] for a in arms if a["name"].startswith("B0501_")],
        "Combo_AB_vs_0501": [a["name"] for a in arms if a["name"].startswith("AB0501_")],
    }
    for gname, gkeys in oof_groups_0501.items():
        oof_g = _run_boardsim_nested_oof(r0501, {k: res_by_arm[k] for k in gkeys}, m7_weights=m7_weights, def_weights=def_weights)
        report["nested_oof_vs_0501"][gname] = oof_g
        print(f"  [OOF {gname}] chosen={oof_g['chosen_by_fold']}", flush=True)
        print(_fmt_bs(f"  OOF:{gname}", oof_g), flush=True)

    # 5-seed null controls on boardsim_ac dev_2_3
    print("\n================ 5-SEED SHUFFLED-SPECTRUM NULL CONTROLS ON BOARDSIM_AC dev_2_3 (vs w18e) ================", flush=True)
    for prefix in ("NULL_Aw18e_all9_0.30", "NULL_Bw18e_off145_1.5_FULL", "NULL_Bw18e_off145_2.0_K1", "NULL_Cw18e_4fam_pg0.01"):
        deltas = []
        for seed in (101, 202, 303, 404, 505):
            r_n = res_by_arm[f"{prefix}_s{seed}"]
            d_m7 = _weighted_delta(r_n["_mrr_flat"], rw18e["_mrr_flat"], rw18e["_strata_flat"], m7_weights)
            deltas.append(d_m7)
        md = float(np.mean(deltas))
        sd = float(np.std(deltas))
        report["null_controls_5seed_vs_w18e"][prefix] = {
            "seeds": [101, 202, 303, 404, 505],
            "m7_deltas": deltas,
            "m7_mean": md,
            "m7_std": sd,
            "pass_le_0p0002": bool(md <= 0.0002),
            "pass_abs_le_0p0002": bool(abs(md) <= 0.0002),
        }
        print(f"  {prefix:32s} | m7_mean={md:+.5f} (sd={sd:.5f}) | seeds={[round(x, 5) for x in deltas]} | pass(<=+0.0002)={md <= 0.0002}", flush=True)

    out_p = OUT_DIR / "boardsim_dev23_report.json"
    out_p.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"\n[{time.monotonic()-t0:.1f}s] Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
