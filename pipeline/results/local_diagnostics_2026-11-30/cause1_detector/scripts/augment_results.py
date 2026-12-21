"""Augment exp1_exp2_results.json with two critical forensic refinements discovered during audit:

1. Exp 1 Zero-Prior Pure-Spectral Decomposition:
   Separates genuine spectral-only detectability (glacier, flare_v1, flare_v2, ranker_raw,
   frag_v2, combined spectral score sp, and pure-spectral margins — ZERO database/literature prior)
   from database-prior detectability (`top1_prior` implicitly recovered when LR has both
   `top1_score` and individual spectral/formula features).
2. Exp 2 Ring-Preserving rdFMCS (`ringMatchesRingOnly=True, completeRingsOnly=True`, timeout=1s):
   Eliminates the broken-ring acyclic subgraph artifact of default `rdFMCS.FindMCS` across
   100% of NP04 (980 molecules) + the exact same 300 GNPS sample, storing both `ring_complete`
   (chemically faithful primary) and `unconstrained_default` in JSON.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path("/home/dean/mass-spec-exp-cause1-detector")
sys.path.insert(0, str(WORKTREE_ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from build.cause1_local.run_exp1_exp2 import (
    COMBINER_V2_JSON,
    DEV_CANDS,
    DEV_DATASETS,
    DEV_FOLDS,
    DEV_SPECTRA,
    ENS4_SET,
    EVAL_RUNS,
    FLARE_V1_SCORES,
    FLARE_V2_SCORES,
    FORENSIC_DIR,
    ICEBERG_SCORES,
    NP_DATASETS,
    OUT_DIR,
    SETRANK_DEV_CACHE,
    binary_detector_metrics,
    compute_dense_formula_rank,
    cv_logreg_oof,
    load_all_packs,
    log,
    rank_subset,
    score_s4_subset,
    solved_core_fp_analysis,
)
from pipeline.isomer_rank import scorers, spectral_combiner_v2 as scv2

RDLogger.DisableLog("rdApp.*")


def _mcs_ring_complete_worker(pair: tuple[str, str]) -> tuple[str, str, int, int, int, bool]:
    RDLogger.DisableLog("rdApp.*")
    s1, s2 = pair
    m1 = Chem.MolFromSmiles(s1)
    m2 = Chem.MolFromSmiles(s2)
    if m1 is None or m2 is None:
        return (s1, s2, -1, 0, 0, False)
    Chem.RemoveStereochemistry(m1)
    Chem.RemoveStereochemistry(m2)
    n1 = int(m1.GetNumHeavyAtoms())
    n2 = int(m2.GetNumHeavyAtoms())
    res = rdFMCS.FindMCS([m1, m2], timeout=1, ringMatchesRingOnly=True, completeRingsOnly=True)
    return (s1, s2, int(res.numAtoms), n1, n2, bool(res.canceled))


def _summarize_mcs_slice(df_s: pd.DataFrame, prefix: str) -> dict[str, Any]:
    sub = df_s[df_s[f"{prefix}_diff_top5"].notna()]
    if len(sub) == 0:
        return {}
    d1 = sub[f"{prefix}_diff_top1"].to_numpy(np.float64)
    d5 = sub[f"{prefix}_diff_top5"].to_numpy(np.float64)
    f1 = sub[f"{prefix}_frac_top1"].to_numpy(np.float64)
    f5 = sub[f"{prefix}_frac_top5"].to_numpy(np.float64)
    return {
        "n_evaluated": int(len(sub)),
        "timeout_pair_rate_pct": round(float(sub[f"{prefix}_timeout_frac_top5"].mean() * 100.0), 2),
        "top1_heavy_atom_diff_median": round(float(np.median(d1)), 2),
        "top1_heavy_atom_diff_iqr": [round(float(np.quantile(d1, 0.25)), 2), round(float(np.quantile(d1, 0.75)), 2)],
        "top1_dist_frac_median": round(float(np.median(f1)), 4),
        "best_top5_heavy_atom_diff_median": round(float(np.median(d5)), 2),
        "best_top5_heavy_atom_diff_iqr": [round(float(np.quantile(d5, 0.25)), 2), round(float(np.quantile(d5, 0.75)), 2)],
        "best_top5_heavy_atom_diff_le_2_pct": round(float((d5 <= 2).mean() * 100.0), 2),
        "best_top5_heavy_atom_diff_le_4_pct": round(float((d5 <= 4).mean() * 100.0), 2),
        "best_top5_heavy_atom_diff_le_6_pct": round(float((d5 <= 6).mean() * 100.0), 2),
        "best_top5_dist_frac_median": round(float(np.median(f5)), 4),
        "best_top5_dist_frac_mean": round(float(np.mean(f5)), 4),
    }


def main() -> None:
    t0 = time.time()
    res_path = OUT_DIR / "exp1_exp2_results.json"
    results = json.loads(res_path.read_text())

    meta, packs, cv2_cfg, w_ship = load_all_packs()
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])

    df_re = pd.read_parquet(OUT_DIR / "exp1_features_recomputed.parquet")

    # 1. Extract top1_prior, pure spectral score `top1_sp`, `max_sp`, pure-spectral margins,
    #    and Condition (B) Top-5 candidate rows for ring-complete rdFMCS.
    log("=== Part 1: Computing Zero-Prior Pure-Spectral Features & Top-5 B pairs ===")
    extra_rows = []
    b_top5_by_mode: dict[str, dict[str, dict[int, np.ndarray]]] = {"noref": {}, "nolib": {}}
    true_row_by_ds: dict[str, dict[int, int]] = {}
    elig_by_ds: dict[str, np.ndarray] = {}

    for ds in DEV_DATASETS:
        pk = packs[ds]
        mol_arr = pk["mol_arr"]
        is_ans = pk["is_ans"]
        in_sh = pk["in_shortlist"]
        mol_folds = pk["mol_folds"]
        n_rows = len(mol_arr)
        n_mol = pk["n_mol"]

        order = np.argsort(mol_arr, kind="stable")
        ms = mol_arr[order]
        seg = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1]])
        ends = np.r_[seg[1:], len(order)]
        rows_by_mi = {int(ms[a]): order[a:b] for a, b in zip(seg.tolist(), ends.tolist())}

        elig = []
        tr_row = {}
        for mi in range(n_mol):
            if str(mol_folds[mi]) not in DEV_FOLDS:
                continue
            r_m = rows_by_mi.get(mi)
            if r_m is None:
                continue
            ans_sh = r_m[is_ans[r_m] & in_sh[r_m]]
            if len(ans_sh) == 0:
                continue
            elig.append(mi)
            tr_row[mi] = int(ans_sh[0])
        elig_arr = np.array(elig, dtype=np.int64)
        elig_by_ds[ds] = elig_arr
        true_row_by_ds[ds] = tr_row

        for cond, mask in [("A_present", np.ones(n_rows, dtype=bool)), ("B_ans_deleted", ~is_ans)]:
            ik = np.flatnonzero(mask)
            mk = mol_arr[ik]
            in_sh_k = in_sh[ik]
            short_k = np.flatnonzero(in_sh_k)
            rk_z = scorers.combine_checkpoint_cosines([p[ik] for p in pk["rk_parts"]], mk, mode="zscore_mean")
            prior_k = pk["prior"][ik]
            fllr_k = pk["fllr_f3"][ik]
            gl_k = pk["g2_hyb"][ik]
            f1_k = pk["f1"][ik]
            f2_k = pk["f2"][ik]
            ic_k = pk["ic"][ik]
            frag_k = pk["frag_v2"][ik]
            loss_k = pk["loss_v2"][ik]
            ana_k = pk["ana"][ik]
            rk_raw_k = pk["cos_mean"][ik]

            fla_k = f_w * frag_k + l_w * loss_k + an_w * ana_k
            ba_k = b_w * np.nan_to_num(rk_z[short_k], nan=0.0) + np.where(np.isfinite(gl_k[short_k]), c_w * gl_k[short_k], 0.0)
            nsp_k, _ = scv2.apply_combiner(
                cv2_cfg,
                mk,
                short_k,
                n_mol,
                {"ranker": rk_z[short_k], "glacier": gl_k[short_k], "flare_v1": f1_k[short_k], "flare_v2": f2_k[short_k], "iceberg": ic_k[short_k]},
                ba_k,
                pk["regimes"],
            )
            sp_all = b_w * np.nan_to_num(rk_z, nan=0.0)
            sp_all[short_k] = fla_k[short_k] + nsp_k
            tot_k = prior_k + a_w * fllr_k + sp_all
            dense_f = compute_dense_formula_rank(mk, pk["frank"][ik], n_mol)

            sc_dict = {
                "idx_keep": ik,
                "mol_k": mk,
                "in_sh_k": in_sh_k,
                "tot_k": tot_k,
                "frank_k": pk["frank"][ik],
                "dense_frank_k": dense_f,
            }
            for lib_mode in ("noref", "nolib"):
                perm, _, _, _ = rank_subset(pk, sc_dict, lib_mode=lib_mode)
                pm = mk[perm]
                starts = np.searchsorted(pm, np.arange(n_mol))
                ends_p = np.r_[starts[1:], len(perm)]
                if cond == "B_ans_deleted":
                    b_top5_by_mode[lib_mode][ds] = {}
                for mi in elig_arr.tolist():
                    a_i, b_i = int(starts[mi]), int(ends_p[mi])
                    pmol = perm[a_i:b_i]
                    if cond == "B_ans_deleted":
                        b_top5_by_mode[lib_mode][ds][mi] = ik[pmol[:5]]
                    r0 = int(pmol[0])
                    sp_m = sp_all[pmol]
                    sp_sorted = np.sort(sp_m)[::-1]
                    sh_mol = pmol[in_sh_k[pmol]]

                    def _m12(arr: np.ndarray) -> float:
                        fin = arr[np.isfinite(arr)]
                        if len(fin) < 2:
                            return np.nan
                        s = np.sort(fin)[::-1]
                        return float(s[0] - s[1])

                    extra_rows.append(
                        {
                            "dataset": ds,
                            "molecule_id": pk["mols"][mi],
                            "condition": cond,
                            "lib_mode": lib_mode,
                            "top1_prior": float(prior_k[r0]),
                            "top1_sp": float(sp_all[r0]),
                            "max_sp": float(sp_sorted[0]),
                            "sp_margin_1_2": float(sp_sorted[0] - sp_sorted[1]) if len(sp_sorted) >= 2 else np.nan,
                            "sp_margin_1_5": float(sp_sorted[0] - sp_sorted[4]) if len(sp_sorted) >= 5 else np.nan,
                            "gl_margin_1_2": _m12(gl_k[sh_mol]),
                            "f2_margin_1_2": _m12(f2_k[sh_mol]),
                            "rk_margin_1_2": _m12(rk_raw_k[sh_mol]),
                        }
                    )

    df_ex = pd.DataFrame(extra_rows)
    df_ab = df_re[df_re["condition"].isin(["A_present", "B_ans_deleted"])].merge(
        df_ex, on=["dataset", "molecule_id", "condition", "lib_mode"], how="inner"
    )
    assert len(df_ab) == len(df_ex)

    # Evaluate Zero-Prior Pure-Spectral Decomposition
    decomp: dict[str, Any] = {}
    ps_only_cols = [
        "top1_glacier",
        "max_glacier",
        "top1_flare_v1",
        "top1_flare_v2",
        "max_flare_v2",
        "top1_ranker_raw",
        "max_ranker_raw",
        "top1_frag_v2",
    ]
    ps_plus_spmargin_cols = ps_only_cols + [
        "top1_sp",
        "max_sp",
        "sp_margin_1_2",
        "sp_margin_1_5",
        "gl_margin_1_2",
        "f2_margin_1_2",
        "rk_margin_1_2",
    ]

    for lib_mode in ("noref", "nolib"):
        sub_m = df_ab[df_ab["lib_mode"] == lib_mode].copy().reset_index(drop=True)
        np_m = sub_m[sub_m["dataset"].isin(NP_DATASETS)].copy().reset_index(drop=True)
        gnps_m = sub_m[sub_m["dataset"] == "gnps_timstof_stress"].copy().reset_index(drop=True)
        env_m_mask = (np_m["dataset"] == "enveda_natural_products").to_numpy()
        pub_m_mask = (np_m["dataset"] == "public_natural_products").to_numpy()

        oof_ps_only_np, coef_ps_only_np, _ = cv_logreg_oof(np_m, "B_ans_deleted", ps_only_cols, c_reg=1.0)
        oof_ps_mar_np, coef_ps_mar_np, _ = cv_logreg_oof(np_m, "B_ans_deleted", ps_plus_spmargin_cols, c_reg=1.0)
        oof_ps_only_g, _, _ = cv_logreg_oof(gnps_m, "B_ans_deleted", ps_only_cols, c_reg=1.0)
        oof_ps_mar_g, _, _ = cv_logreg_oof(gnps_m, "B_ans_deleted", ps_plus_spmargin_cols, c_reg=1.0)

        y_np = (np_m["condition"] == "B_ans_deleted").to_numpy(np.int64)
        m_np = np_m["molecule_id"].to_numpy()
        y_g = (gnps_m["condition"] == "B_ans_deleted").to_numpy(np.int64)
        m_g = gnps_m["molecule_id"].to_numpy()

        mode_d: dict[str, Any] = {
            "top1_prior_alone": {
                "np_folds_0_4": binary_detector_metrics(y_np, -np_m["top1_prior"].to_numpy(float), mol_ids=m_np, n_boot=1000),
                "enveda_0_4": binary_detector_metrics(y_np[env_m_mask], -np_m.loc[env_m_mask, "top1_prior"].to_numpy(float), mol_ids=m_np[env_m_mask], n_boot=1000),
                "public_np_0_4": binary_detector_metrics(y_np[pub_m_mask], -np_m.loc[pub_m_mask, "top1_prior"].to_numpy(float), mol_ids=m_np[pub_m_mask], n_boot=500),
                "gnps_stress_0_4": binary_detector_metrics(y_g, -gnps_m["top1_prior"].to_numpy(float), mol_ids=m_g, n_boot=500),
            },
            "top1_sp_alone": {
                "np_folds_0_4": binary_detector_metrics(y_np, -np_m["top1_sp"].to_numpy(float), mol_ids=m_np, n_boot=500),
                "enveda_0_4": binary_detector_metrics(y_np[env_m_mask], -np_m.loc[env_m_mask, "top1_sp"].to_numpy(float), mol_ids=m_np[env_m_mask], n_boot=500),
                "gnps_stress_0_4": binary_detector_metrics(y_g, -gnps_m["top1_sp"].to_numpy(float), mol_ids=m_g, n_boot=300),
            },
            "sp_margin_1_2_alone": {
                "np_folds_0_4": binary_detector_metrics(y_np, -np_m["sp_margin_1_2"].to_numpy(float), mol_ids=m_np, n_boot=500),
                "enveda_0_4": binary_detector_metrics(y_np[env_m_mask], -np_m.loc[env_m_mask, "sp_margin_1_2"].to_numpy(float), mol_ids=m_np[env_m_mask], n_boot=500),
                "gnps_stress_0_4": binary_detector_metrics(y_g, -gnps_m["sp_margin_1_2"].to_numpy(float), mol_ids=m_g, n_boot=300),
            },
            "lr_zero_prior_pure_spectral_only": {
                "features": ps_only_cols,
                "coefs_np04": coef_ps_only_np,
                "np_folds_0_4": binary_detector_metrics(y_np, oof_ps_only_np, mol_ids=m_np, n_boot=1000),
                "enveda_0_4": binary_detector_metrics(y_np[env_m_mask], oof_ps_only_np[env_m_mask], mol_ids=m_np[env_m_mask], n_boot=1000),
                "public_np_0_4": binary_detector_metrics(y_np[pub_m_mask], oof_ps_only_np[pub_m_mask], mol_ids=m_np[pub_m_mask], n_boot=500),
                "gnps_stress_0_4": binary_detector_metrics(y_g, oof_ps_only_g, mol_ids=m_g, n_boot=500),
            },
            "lr_zero_prior_pure_spectral_plus_sp_margins": {
                "features": ps_plus_spmargin_cols,
                "coefs_np04": coef_ps_mar_np,
                "np_folds_0_4": binary_detector_metrics(y_np, oof_ps_mar_np, mol_ids=m_np, n_boot=1000),
                "enveda_0_4": binary_detector_metrics(y_np[env_m_mask], oof_ps_mar_np[env_m_mask], mol_ids=m_np[env_m_mask], n_boot=1000),
                "public_np_0_4": binary_detector_metrics(y_np[pub_m_mask], oof_ps_mar_np[pub_m_mask], mol_ids=m_np[pub_m_mask], n_boot=500),
                "gnps_stress_0_4": binary_detector_metrics(y_g, oof_ps_mar_g, mol_ids=m_g, n_boot=500),
                "solved_core_fp_np04": solved_core_fp_analysis(np_m, oof_ps_mar_np, "B_ans_deleted", "A_present"),
                "solved_core_fp_enveda": solved_core_fp_analysis(np_m[env_m_mask], oof_ps_mar_np[env_m_mask], "B_ans_deleted", "A_present"),
            },
        }
        if lib_mode == "noref":
            non_lib = (np_m["top1_lib_promoted"] < 0.5).to_numpy()
            mode_d["lr_zero_prior_pure_spectral_plus_sp_margins"]["np_lib_promoted_false"] = binary_detector_metrics(
                y_np[non_lib], oof_ps_mar_np[non_lib], mol_ids=m_np[non_lib], n_boot=500
            )
            env_nl = env_m_mask & non_lib
            mode_d["lr_zero_prior_pure_spectral_plus_sp_margins"]["enveda_lib_promoted_false"] = binary_detector_metrics(
                y_np[env_nl], oof_ps_mar_np[env_nl], mol_ids=m_np[env_nl], n_boot=500
            )
        decomp[lib_mode] = mode_d
        log(
            f"  [Decomp {lib_mode:5s}] prior_alone NP04={mode_d['top1_prior_alone']['np_folds_0_4']['auroc']:.4f} / Env={mode_d['top1_prior_alone']['enveda_0_4']['auroc']:.4f} | "
            f"zero_prior_spectral+sp_margin NP04={mode_d['lr_zero_prior_pure_spectral_plus_sp_margins']['np_folds_0_4']['auroc']:.4f} / Env={mode_d['lr_zero_prior_pure_spectral_plus_sp_margins']['enveda_0_4']['auroc']:.4f}"
        )

    results["exp1_detector"]["zero_prior_decomposition"] = decomp

    # 2. Ring-complete rdFMCS across 100% NP04 + exact same 300 GNPS sample
    log("=== Part 2: Parallel Ring-Complete rdFMCS (ringMatchesRingOnly=True, completeRingsOnly=True) ===")
    rng_gnps = np.random.default_rng(20261130)
    gnps_elig = elig_by_ds["gnps_timstof_stress"]
    gnps_mcs_set = set(rng_gnps.choice(gnps_elig, size=min(300, len(gnps_elig)), replace=False).tolist())

    pairs_set: set[tuple[str, str]] = set()
    for ds in DEV_DATASETS:
        pk = packs[ds]
        smis = pk["smiles"]
        for mi in elig_by_ds[ds].tolist():
            if ds == "gnps_timstof_stress" and mi not in gnps_mcs_set:
                continue
            s_t = str(smis[true_row_by_ds[ds][mi]])
            for lib_mode in ("noref", "nolib"):
                for r in b_top5_by_mode[lib_mode][ds][mi].tolist():
                    s_c = str(smis[r])
                    if s_t != s_c:
                        pairs_set.add((s_t, s_c))

    pairs_list = sorted(pairs_set)
    n_workers = min(24, max(1, len(os.sched_getaffinity(0)) - 2))
    log(f"  Running ring-complete rdFMCS ({n_workers} workers) on {len(pairs_list)} unique Top-5 pairs...")
    t_m = time.time()
    rc_cache: dict[tuple[str, str], tuple[int, int, int, bool]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s1, s2, n_mcs, n1, n2, canc in ex.map(_mcs_ring_complete_worker, pairs_list, chunksize=32):
            rc_cache[(s1, s2)] = (n_mcs, n1, n2, canc)
    log(f"  Ring-complete rdFMCS finished in {time.time() - t_m:.1f} s.")

    for lib_mode in ("noref", "nolib"):
        df_e2 = pd.read_parquet(OUT_DIR / f"exp2_closeness_{lib_mode}.parquet")
        d1_col, d5_col, f1_col, f5_col, to_col = [], [], [], [], []
        for _, row in df_e2.iterrows():
            ds = str(row["dataset"])
            mi = int(row["mi"])
            if ds == "gnps_timstof_stress" and mi not in gnps_mcs_set:
                d1_col.append(np.nan); d5_col.append(np.nan); f1_col.append(np.nan); f5_col.append(np.nan); to_col.append(np.nan)
                continue
            pk = packs[ds]
            s_t = str(pk["smiles"][true_row_by_ds[ds][mi]])
            diffs, fracs, tos = [], [], []
            for r in b_top5_by_mode[lib_mode][ds][mi].tolist():
                s_c = str(pk["smiles"][r])
                if s_c == s_t:
                    diffs.append(0.0); fracs.append(0.0); tos.append(0.0)
                else:
                    n_mcs, n1, n2, canc = rc_cache[(s_t, s_c)]
                    mx = max(n1, n2, 1)
                    diffs.append(float(mx - n_mcs))
                    fracs.append(float(1.0 - n_mcs / mx))
                    tos.append(1.0 if canc else 0.0)
            d1_col.append(diffs[0]); d5_col.append(min(diffs)); f1_col.append(fracs[0]); f5_col.append(min(fracs)); to_col.append(float(np.mean(tos)))
        df_e2["rcmcs_diff_top1"] = d1_col
        df_e2["rcmcs_diff_top5"] = d5_col
        df_e2["rcmcs_frac_top1"] = f1_col
        df_e2["rcmcs_frac_top5"] = f5_col
        df_e2["rcmcs_timeout_frac_top5"] = to_col
        df_e2.to_parquet(OUT_DIR / f"exp2_closeness_{lib_mode}.parquet", index=False)

        is_np_e2 = df_e2["dataset"].isin(NP_DATASETS)
        is_gnps_e2 = df_e2["dataset"] == "gnps_timstof_stress"
        slices_e2 = [
            ("enveda_0_4", df_e2["dataset"] == "enveda_natural_products"),
            ("timsbench", df_e2["dataset"] == "timsbench_plant_standards"),
            ("public_np_0_4", df_e2["dataset"] == "public_natural_products"),
            ("np_folds_0_4", is_np_e2),
            ("np_mass_lt500", is_np_e2 & (df_e2["neutral_mass"] < 500.0)),
            ("np_mass_ge500", is_np_e2 & (df_e2["neutral_mass"] >= 500.0)),
            ("gnps_stress_0_4", is_gnps_e2),
            ("gnps_mass_lt500", is_gnps_e2 & (df_e2["neutral_mass"] < 500.0)),
            ("gnps_mass_ge500", is_gnps_e2 & (df_e2["neutral_mass"] >= 500.0)),
        ]
        for sname, m in slices_e2:
            rc_sum = _summarize_mcs_slice(df_e2[m], "rcmcs")
            results["exp2_chemical_closeness"]["by_mode"][lib_mode]["slices"][sname]["mcs_ring_complete_proximity"] = rc_sum
        rc_np = results["exp2_chemical_closeness"]["by_mode"][lib_mode]["slices"]["np_folds_0_4"]["mcs_ring_complete_proximity"]
        rc_env = results["exp2_chemical_closeness"]["by_mode"][lib_mode]["slices"]["enveda_0_4"]["mcs_ring_complete_proximity"]
        log(
            f"  [Ring-complete MCS | {lib_mode:5s}] NP04 Top5 med={rc_np['best_top5_heavy_atom_diff_median']} {rc_np['best_top5_heavy_atom_diff_iqr']} "
            f"(<=2:{rc_np['best_top5_heavy_atom_diff_le_2_pct']}%, <=4:{rc_np['best_top5_heavy_atom_diff_le_4_pct']}%, frac={rc_np['best_top5_dist_frac_median']:.3f}, to={rc_np['timeout_pair_rate_pct']}%) | "
            f"Enveda Top5 med={rc_env['best_top5_heavy_atom_diff_median']} {rc_env['best_top5_heavy_atom_diff_iqr']} (<=2:{rc_env['best_top5_heavy_atom_diff_le_2_pct']}%, <=4:{rc_env['best_top5_heavy_atom_diff_le_4_pct']}%, to={rc_env['timeout_pair_rate_pct']}%)"
        )

    # Update Enveda 10 examples with ring-complete MCS diffs as well
    df_e2_nr = pd.read_parquet(OUT_DIR / "exp2_closeness_noref.parquet").set_index("molecule_id")
    for ex in results["exp2_chemical_closeness"]["enveda_examples_noref"]:
        mid = ex["molecule_id"]
        ex["mcs_ring_complete_diff_top1"] = int(round(float(df_e2_nr.loc[mid, "rcmcs_diff_top1"])))
        ex["mcs_ring_complete_diff_best5"] = int(round(float(df_e2_nr.loc[mid, "rcmcs_diff_top5"])))

    res_path.write_text(json.dumps(results, indent=2) + "\n")
    log(f"Updated {res_path} in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
