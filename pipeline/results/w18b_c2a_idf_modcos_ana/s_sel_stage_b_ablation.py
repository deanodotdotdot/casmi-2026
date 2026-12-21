#!/usr/bin/env python3
"""Stage B Complete S_sel Ablation for Wave 18B Class 2A Experiment 3 (`IDF-ModCos-Ana`).

Strictly on `S_sel` (70% selection split, 2,052 molecules; 0 CASMI / 0 sealed_1_3).
Tests systematically:
  - Part B1: Fine F4 (Capped Fragment-IDF + Ubiquitous-NL suppression) sweep:
      p in {0.5, 0.75, 1.0, 1.25}, sqrt vs I^0.35*mz^0.5, NL cutoffs (2.2 vs 2.8),
      cos vs ent vs cos+ent, Arm A (+-200 Da) vs Arm B (+-400 Da / unrestricted) vs Arm C Hybrid.
  - Part B2 (U2): Stereo-free structural affinity kernel sweep:
      m2, m3, m2+m3, um2, um3, cm2, cm3, cm2+cm3, ctt, cap, m3+cm3+ctt, cm2+cm3+ctt,
      + Mass-directed Asymmetric Tversky Count-Morgan containment (`tcm2`, `tcm3`)!
  - Part B3 (U3): Exact Biochemical ΔFormula Shift Verification (0/1/2-step curated VNG+biochem
      deltas verified against candidate mass & observed dm) + (k_max, tau, kernel) sweep!
  - Part B4 (U4): `up_to_16` Multi-Scan Weighted `LogSumExp` Pooling (`pool_max` vs `mean_wf`
      vs `lse_aff` vs `lse_wf`, `uniform`/`peak_adduct`/`topsim`) + Polarity-Balanced `pos + neg`
      merge + `F4_p10_cos + F4_p10_ent` dual-metric fusion!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import idf_modcos_engine as ENG  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import score_idf_ana as SC  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_idf_modcos_ana"
CACHE_DIR = WORK_DIR / "ssel_cache"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_or_retrieve(
    corpus: ENG.UnifiedRefCorpus,
    q_meta, mz_list, it_list,
    store: SC.IDFAnaStore,
    q_idx: np.ndarray,
    cache_name: str,
    pf: np.ndarray, pn: np.ndarray, nf: np.ndarray, nn: np.ndarray,
    *, idf_p: float, imode: str = "sqrt",
) -> dict[str, np.ndarray]:
    cpath = CACHE_DIR / f"{cache_name}.npz"
    if cpath.is_file():
        d = np.load(cpath)
        packed = {k: d[k] for k in d.files}
        d.close()
        return packed
    t1 = time.time()
    idx = ENG.IDFModCosIndex(
        corpus, pf, pn, nf, nn,
        idf_bin_da=0.01, idf_p=idf_p, intensity_mode=imode,
        k_exact_win=2500, k_exact_wide=2500, min_pre=0.04, log=lambda *a: None,
    )
    packed = ENG.retrieve_for_queries(
        idx, q_meta, mz_list, it_list, q_idx,
        store.hides_pos["noref"], store.hides_keys["noref"],
        k_keep_win=96, k_keep_wide=96, min_matched=2, threads=6,
    )
    del idx
    np.savez_compressed(cpath, **packed)
    log(f"  [retrieved] {cache_name}: {len(q_idx):,} scans in {time.time()-t1:.1f}s")
    return packed


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    corpus = ENG.UnifiedRefCorpus(include_pool_b=True, log=log)
    q_meta, mz_list, it_list = ENG.load_dev04_queries(log=log)
    store = SC.IDFAnaStore(corpus.mol_keys, corpus.mol_ik14, corpus.mol_smiles, corpus.mol_is_e180, q_meta, log=log)
    ev = SC.FastSSelEvaluator(store)

    in_sel = np.array([(str(d), str(m)) in ev.sel_mols for d, m in zip(q_meta["dataset"], q_meta["molecule_id"])], dtype=bool)
    q_sel_u3 = np.flatnonzero((q_meta["tier"] == "up_to_3").to_numpy() & q_meta["usable_monomer"].to_numpy(dtype=bool) & in_sel)
    q_sel_u16 = np.flatnonzero((q_meta["tier"] == "up_to_16").to_numpy() & q_meta["usable_monomer"].to_numpy(dtype=bool) & in_sel)

    idf_prod = np.load(WORK_DIR / "idf_tables.npz")
    pf = idf_prod["pos_frag_idf_01"].astype(np.float32)
    pn = idf_prod["pos_nl_idf_01"].astype(np.float32)
    nf = idf_prod["neg_frag_idf_01"].astype(np.float32)
    nn = idf_prod["neg_nl_idf_01"].astype(np.float32)

    pf_c55 = np.minimum(pf, 5.5)
    nf_c55 = np.minimum(nf, 5.5)
    pn_u22 = np.where(pn < 2.2, pn, 99.0).astype(np.float32)
    nn_u22 = np.where(nn < 2.2, nn, 99.0).astype(np.float32)
    pn_u28 = np.where(pn < 2.8, pn, 99.0).astype(np.float32)
    nn_u28 = np.where(nn < 2.8, nn, 99.0).astype(np.float32)

    fp_std = {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}
    results: dict[str, Any] = {"B1": {}, "B2_U2": {}, "B3_U3": {}, "B4_U4": {}}

    def _log_eval(sec: str, name: str, val: np.ndarray, cov: np.ndarray, extra: dict | None = None) -> dict[str, Any]:
        m = ev.eval_signal(val, cov)
        bf = m["vs_b_full"]
        bs = m["vs_b_spec"]
        results[sec][name] = {**m, **(extra or {})}
        log(
            f"  {name:38s} | Bfull np={bf['np_eq']:+.5f} (env={bf['enveda']:+.5f} pub={bf['public_np']:+.5f} "
            f"tb={bf['timsbench']:+.5f} gnps={bf['gnps']:+.5f}) | Bspec={bs['np_eq']:+.5f} | r_raw={m['r_vs_raw_ana']:.3f}"
        )
        return m

    # =========================================================================
    log("=== [Part B1] Fine F4 IDF Power / Intensity / NL-Cutoff / Metric Sweep (S_sel up_to_3) ===")
    p_u3_f4_05 = get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3, "ssel_u3_F4_cap55_ubiqNL_p05", pf_c55, pn_u22, nf_c55, nn_u22, idf_p=0.50)
    p_u3_f4_75 = get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3, "ssel_u3_F4_cap55_ubiqNL_p075", pf_c55, pn_u22, nf_c55, nn_u22, idf_p=0.75)
    p_u3_f4_10 = get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3, "ssel_u3_F4_cap55_ubiqNL_p10", pf_c55, pn_u22, nf_c55, nn_u22, idf_p=1.00)
    p_u3_f4_125 = get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3, "ssel_u3_F4_cap55_ubiqNL_p125", pf_c55, pn_u22, nf_c55, nn_u22, idf_p=1.25)
    p_u3_f4_10_mz = get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3, "ssel_u3_F4_cap55_ubiqNL_p10_mz05", pf_c55, pn_u22, nf_c55, nn_u22, idf_p=1.00, imode="pow35_mz05")
    p_u3_f4_10_u28 = get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3, "ssel_u3_F4_cap55_ubiqNL28_p10", pf_c55, pn_u28, nf_c55, nn_u28, idf_p=1.00)

    b1_packs = [
        ("F4_p05", p_u3_f4_05),
        ("F4_p075", p_u3_f4_75),
        ("F4_p10", p_u3_f4_10),
        ("F4_p125", p_u3_f4_125),
        ("F4_p10_mz05", p_u3_f4_10_mz),
        ("F4_p10_nl28", p_u3_f4_10_u28),
    ]
    for pname, pk in b1_packs:
        for s_lbl, brs, mdm in [
            ("w200_cos",    (("win_cos", "cos", 0.0),), None),
            ("w200_ent",    (("win_ent", "ent", 0.0),), None),
            ("w200_cosent", (("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0)), None),
            ("w400_cos",    (("wide_cos", "cos", 0.0),), 400.0),
            ("w400_cosent", (("wide_cos", "cos_ent", 0.0), ("wide_ent", "cos_ent", 0.0)), 400.0),
            ("unres_cosent",(("wide_cos", "cos_ent", 0.0), ("wide_ent", "cos_ent", 0.0)), None),
        ]:
            r = store.score_packed(pk, branches=brs, fp_weights=fp_std, tier="up_to_3", k_max=32, kernel="soft", tau=0.08, min_matched=4, max_abs_dm=mdm, mol_subset=ev.sel_mols)
            _log_eval("B1", f"{pname}_{s_lbl}", r["val"], r["cov"])

    # Pick winning B1 pack + branch
    best_b1_key = max(results["B1"], key=lambda k: results["B1"][k]["vs_b_full"]["np_eq"])
    log(f"==> Best B1 on S_sel B_full: {best_b1_key} (np_eq={results['B1'][best_b1_key]['vs_b_full']['np_eq']:+.5f})")

    # Also test dual-metric fusion (F4_p10 w200_cos + F4_p10 w200_ent, and F4_p10 w200_cos + F4_p05 w400_ent)
    r_p10c = store.score_packed(p_u3_f4_10, branches=(("win_cos", "cos", 0.0),), fp_weights=fp_std, tier="up_to_3", k_max=32, kernel="soft", tau=0.08, min_matched=4, mol_subset=ev.sel_mols)
    r_p10e = store.score_packed(p_u3_f4_10, branches=(("win_ent", "ent", 0.0),), fp_weights=fp_std, tier="up_to_3", k_max=32, kernel="soft", tau=0.08, min_matched=4, mol_subset=ev.sel_mols)
    r_p05e = store.score_packed(p_u3_f4_05, branches=(("wide_ent", "ent", 0.0),), fp_weights=fp_std, tier="up_to_3", k_max=32, kernel="soft", tau=0.08, min_matched=4, max_abs_dm=400.0, mol_subset=ev.sel_mols)
    v10c, _ = SC.global_unit_scale(r_p10c["val"], r_p10c["cov"])
    v10e, _ = SC.global_unit_scale(r_p10e["val"], r_p10e["cov"])
    v05e, _ = SC.global_unit_scale(r_p05e["val"], r_p05e["cov"])
    for fname, vec, cov in [
        ("fusion_p10c50_p10e50", 0.5 * v10c + 0.5 * v10e, r_p10c["cov"] | r_p10e["cov"]),
        ("fusion_p10c60_p10e40", 0.6 * v10c + 0.4 * v10e, r_p10c["cov"] | r_p10e["cov"]),
        ("fusion_p10c50_p05w400e50", 0.5 * v10c + 0.5 * v05e, r_p10c["cov"] | r_p05e["cov"]),
    ]:
        vwf, cwf = SC.center_within_formula(vec, store.sl_df, cov)
        _log_eval("B1", fname, vwf, cwf)

    # =========================================================================
    # Use F4_p10 (cos_ent & cos) for U2 & U3 ablations
    log("\n=== [Part B2 / U2] Stereo-Free Structural Affinity Kernel Sweep (on F4_p10 w200_cos & w200_cosent) ===")
    fp_grid = [
        ("U2_bin_m2",              {"m2": 1.0}),
        ("U2_bin_m3",              {"m3": 1.0}),
        ("U2_bin_m23_40_60",       {"m2": 0.4, "m3": 0.6}),
        ("U2_unhash_um3",          {"um3": 1.0}),
        ("U2_count_cm2",           {"cm2": 1.0}),
        ("U2_count_cm3",           {"cm3": 1.0}),
        ("U2_count_cm23_35_65",    {"cm2": 0.35, "cm3": 0.65}),
        ("U2_count_ctt",           {"ctt": 1.0}),
        ("U2_count_cm23_ctt",      {"cm2": 0.30, "cm3": 0.50, "ctt": 0.20}),
        ("U2_m3_cm3_ctt",          {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}),
        ("U2_m3_cm2_cm3_ctt",      {"m3": 0.20, "cm2": 0.20, "cm3": 0.40, "ctt": 0.20}),
        ("U2_tversky_tcm3",        {"tcm3": 1.0}),
        ("U2_hyb_cm3_tcm3_ctt",    {"cm3": 0.40, "tcm3": 0.25, "m3": 0.20, "ctt": 0.15}),
        ("U2_all4_cm23_ctt_cap",   {"cm2": 0.20, "cm3": 0.45, "ctt": 0.20, "cap": 0.15}),
    ]
    for fname, fpw in fp_grid:
        r = store.score_packed(
            p_u3_f4_10, branches=(("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0)),
            fp_weights=fpw, tier="up_to_3", k_max=32, kernel="soft", tau=0.08, min_matched=4, mol_subset=ev.sel_mols,
        )
        _log_eval("B2_U2", fname, r["val"], r["cov"])

    best_u2_name = max(results["B2_U2"], key=lambda k: results["B2_U2"][k]["vs_b_full"]["np_eq"])
    best_u2_fpw = dict(fp_grid)[best_u2_name]
    log(f"==> Best U2 FP kernel: {best_u2_name} ({best_u2_fpw})")

    # =========================================================================
    log("\n=== [Part B3 / U3] Exact ΔFormula Shift Verification + (K, tau, kernel) Sweep (S_sel up_to_3) ===")
    df_grid = [
        ("U3_off",               (0.0, 0.0, 0.0), True),
        ("U3_iso1_b05_b02_dm",   (1.0, 0.5, 0.2), True),
        ("U3_iso2_b10_b03_dm",   (2.0, 1.0, 0.3), True),
        ("U3_iso3_b15_b05_dm",   (3.0, 1.5, 0.5), True),
        ("U3_iso0_b15_b04_dm",   (0.0, 1.5, 0.4), True),
        ("U3_iso2_b10_b03_nodm", (2.0, 1.0, 0.3), False),
        ("U3_iso4_b20_b06_dm",   (4.0, 2.0, 0.6), True),
    ]
    for dname, bdf, chk_dm in df_grid:
        r = store.score_packed(
            p_u3_f4_10, branches=(("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0)),
            fp_weights=best_u2_fpw, tier="up_to_3", k_max=32, kernel="soft", tau=0.08, min_matched=4,
            beta_df=bdf, check_obs_dm=chk_dm, mol_subset=ev.sel_mols,
        )
        _log_eval("B3_U3", f"ce_{dname}", r["val"], r["cov"])

    # Also test U3 on pure F4_p10 w200_cos AND on wide400_cosent (where ΔFormula filters distant noise!)
    for lbl, pk, brs, mdm, bdf in [
        ("p10cos_df_off",        p_u3_f4_10, (("win_cos", "cos", 0.0),),  None,  (0.0, 0.0, 0.0)),
        ("p10cos_df_20_10_03",   p_u3_f4_10, (("win_cos", "cos", 0.0),),  None,  (2.0, 1.0, 0.3)),
        ("p10cos_df_30_15_05",   p_u3_f4_10, (("win_cos", "cos", 0.0),),  None,  (3.0, 1.5, 0.5)),
        ("p10ent_df_off",        p_u3_f4_10, (("win_ent", "ent", 0.0),),  None,  (0.0, 0.0, 0.0)),
        ("p10ent_df_20_10_03",   p_u3_f4_10, (("win_ent", "ent", 0.0),),  None,  (2.0, 1.0, 0.3)),
        ("p10w400ce_df_20_10_03",p_u3_f4_10, (("wide_cos", "cos_ent", 0.0), ("wide_ent", "cos_ent", 0.0)), 400.0, (2.0, 1.0, 0.3)),
        ("p10unresce_df_30_15_05",p_u3_f4_10,(("wide_cos", "cos_ent", 0.0), ("wide_ent", "cos_ent", 0.0)), None,  (3.0, 1.5, 0.5)),
    ]:
        r = store.score_packed(
            pk, branches=brs, fp_weights=best_u2_fpw, tier="up_to_3", k_max=32, kernel="soft", tau=0.08,
            min_matched=4, max_abs_dm=mdm, beta_df=bdf, check_obs_dm=True, mol_subset=ev.sel_mols,
        )
        _log_eval("B3_U3", lbl, r["val"], r["cov"])

    # (k_max, tau, kernel) sweep on F4_p10 cos_ent + best U3
    best_u3_name = max((k for k in results["B3_U3"] if k.startswith("ce_U3_")), key=lambda k: results["B3_U3"][k]["vs_b_full"]["np_eq"])
    best_bdf = dict((f"ce_{n}", b) for n, b, _ in df_grid)[best_u3_name]
    log(f"==> Best U3 ΔFormula boost: {best_u3_name} (beta_df={best_bdf})")

    for k_m, tau_v, kern in [
        (16, 0.05, "soft"), (16, 0.08, "soft"), (32, 0.05, "soft"), (32, 0.08, "soft"),
        (32, 0.12, "soft"), (64, 0.08, "soft"), (32, 0.08, "pow3_mean"), (32, 0.08, "maxp3"),
    ]:
        r = store.score_packed(
            p_u3_f4_10, branches=(("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0)),
            fp_weights=best_u2_fpw, tier="up_to_3", k_max=k_m, kernel=kern, tau=tau_v,
            min_matched=4, beta_df=best_bdf, check_obs_dm=True, mol_subset=ev.sel_mols,
        )
        _log_eval("B3_U3", f"kt_{kern}_k{k_m}_t{int(tau_v*100):02d}", r["val"], r["cov"])

    # =========================================================================
    log("\n=== [Part B4 / U4] Weighted LogSumExp Scan Pooling (`up_to_3` & `up_to_16`) + Polarity Balance ===")
    p_u16_f4_10 = get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u16, "ssel_u16_F4_cap55_ubiqNL_p10", pf_c55, pn_u22, nf_c55, nn_u22, idf_p=1.00)
    p_u16_f4_05 = get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u16, "ssel_u16_F4_cap55_ubiqNL_p05", pf_c55, pn_u22, nf_c55, nn_u22, idf_p=0.50)

    # Test scan pooling on BOTH up_to_3 and up_to_16!
    br_ce = (("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0))
    br_c = (("win_cos", "cos", 0.0),)
    br_e = (("win_ent", "ent", 0.0),)
    br_w400 = (("wide_cos", "cos_ent", 0.0), ("wide_ent", "cos_ent", 0.0))

    for tier_lbl, pk in (("u3_p10", p_u3_f4_10), ("u16_p10", p_u16_f4_10), ("u16_p05", p_u16_f4_05)):
        tier_s = "up_to_3" if tier_lbl.startswith("u3") else "up_to_16"
        for s_lbl, brs, mdm, s_agg, s_tau, s_w in [
            ("ce_poolmax",      br_ce, None, "pool_max", 0.05, "uniform"),
            ("ce_meanwf_unif",  br_ce, None, "mean_wf",  1e9,  "uniform"),
            ("ce_lseaff_t05",   br_ce, None, "lse_aff",  0.05, "uniform"),
            ("ce_lseaff_t10",   br_ce, None, "lse_aff",  0.10, "uniform"),
            ("ce_lsewf_t05",    br_ce, None, "lse_wf",   0.05, "uniform"),
            ("ce_lsewf_t05_ts", br_ce, None, "lse_wf",   0.05, "topsim"),
            ("ce_lsewf_t10_pa", br_ce, None, "lse_wf",   0.10, "peak_adduct"),
            ("cos_lsewf_t05",   br_c,  None, "lse_wf",   0.05, "uniform"),
            ("ent_lsewf_t05",   br_e,  None, "lse_wf",   0.05, "uniform"),
            ("w400_lsewf_t05",  br_w400, 400.0, "lse_wf", 0.05, "uniform"),
        ]:
            r = store.score_packed(
                pk, branches=brs, fp_weights=best_u2_fpw, tier=tier_s,
                k_max=32, kernel="soft", tau=0.08, min_matched=4, max_abs_dm=mdm,
                beta_df=best_bdf, check_obs_dm=True,
                scan_agg=s_agg, scan_tau=s_tau, scan_weight_mode=s_w, mol_subset=ev.sel_mols,
            )
            _log_eval("B4_U4", f"{tier_lbl}_{s_lbl}", r["val"], r["cov"])

        # Polarity-balanced pos + neg merge with LogSumExp!
        rp = store.score_packed(
            pk, branches=br_ce, fp_weights=best_u2_fpw, tier=tier_s,
            k_max=32, kernel="soft", tau=0.08, min_matched=4, beta_df=best_bdf, check_obs_dm=True,
            only_pos=True, scan_agg="lse_wf", scan_tau=0.05, scan_weight_mode="uniform", mol_subset=ev.sel_mols,
        )
        rn = store.score_packed(
            pk, branches=br_ce, fp_weights=best_u2_fpw, tier=tier_s,
            k_max=32, kernel="soft", tau=0.08, min_matched=4, beta_df=best_bdf, check_obs_dm=True,
            only_neg=True, scan_agg="lse_wf", scan_tau=0.05, scan_weight_mode="uniform", mol_subset=ev.sel_mols,
        )
        for wn in (0.30, 0.45, 0.50):
            vc, cc = SC.combine_pos_neg(rp, rn, store.sl_df, w_neg_both=wn)
            _log_eval("B4_U4", f"{tier_lbl}_polbal_wn{int(wn*100):02d}", vc, cc)

        # Also test polarity-balanced cos!
        rpc = store.score_packed(
            pk, branches=br_c, fp_weights=best_u2_fpw, tier=tier_s,
            k_max=32, kernel="soft", tau=0.08, min_matched=4, beta_df=best_bdf, check_obs_dm=True,
            only_pos=True, scan_agg="lse_wf", scan_tau=0.05, scan_weight_mode="uniform", mol_subset=ev.sel_mols,
        )
        rnc = store.score_packed(
            pk, branches=br_c, fp_weights=best_u2_fpw, tier=tier_s,
            k_max=32, kernel="soft", tau=0.08, min_matched=4, beta_df=best_bdf, check_obs_dm=True,
            only_neg=True, scan_agg="lse_wf", scan_tau=0.05, scan_weight_mode="uniform", mol_subset=ev.sel_mols,
        )
        vc, cc = SC.combine_pos_neg(rpc, rnc, store.sl_df, w_neg_both=0.45)
        _log_eval("B4_U4", f"{tier_lbl}_cos_polbal_wn45", vc, cc)

    out_path = WORK_DIR / "stage_b_ablation.json"
    out_path.write_text(json.dumps({"schema_version": "w18b_idf_stage_b/v1", "seconds": round(time.time() - t0, 1), "results": results}, indent=2) + "\n")
    log(f"STAGE B COMPLETE in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
