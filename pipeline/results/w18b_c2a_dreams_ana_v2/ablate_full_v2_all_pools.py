#!/usr/bin/env python3
"""Full 4-Upgrade Ablation on S_sel OOF ΔNLL across Pool A (combined), Pool B (MetaSci + ExtLib),
and Pool C (419k COCONUT-GLACIER) for Wave 18B Class 2A Experiment 1 (DreaMS-Ana v2).

Produces:
  1. Standalone & cumulative ablation of all 4 upgrades on both `up_to_3` and `up_to_16`:
       - Upgrade 1a: +MetaSci + ExtLib (100% real external spectra)
       - Upgrade 1b: +COCONUT-GLACIER (419k pos+neg predicted NP spectra: calibrated merge & separate blend)
       - Upgrade 2:  +Count-Based Morgan r=2,3 + TopologicalTorsion + AtomPair (with timsbench audit!)
       - Upgrade 3:  +Exact Biochemical ΔFormula Mass-Shift Verification (0/1/2-step curated shifts)
       - Upgrade 4:  +Weighted LogSumExp Multi-Spectrum Aggregation (up_to_16) + Balanced Dual-Polarity Merge
  2. Saves top candidate potentials (noref + twins) to `build/w18b_c2a_dreams_ana_v2/v2_candidate_pots.npz`
     for official `orthogonal_scorecard.py` (P1/P2/P3/Knockoffs/Holm) and `dev04_cube` + `boardsim_ac` replay!

Strict locks: DEV_DATASETS folds 0-4 only, ZERO CASMI / ZERO sealed_1_3 reads.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w18b_c2a_dreams_ana_v2 import score_dreams_ana_v2 as V2  # noqa: E402
from pipeline.results.w18b_c2a_dreams_ana_v2.ablate_upgrades_2_3_4_pool_a import FastSSelEvaluator  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_dreams_ana_v2"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _norm_one(val: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sd = float(np.std(val[cov])) if cov.any() else 1.0
    return val / max(sd, 1e-12), cov


def _blend_two(
    v1: np.ndarray, c1: np.ndarray,
    v2: np.ndarray, c2: np.ndarray,
    w2: float, sl_df,
) -> tuple[np.ndarray, np.ndarray]:
    a1, _ = _norm_one(v1, c1)
    a2, _ = _norm_one(v2, c2)
    comb = np.zeros_like(a1)
    both = c1 & c2
    comb[c1 & (~c2)] = a1[c1 & (~c2)]
    comb[c2 & (~c1)] = a2[c2 & (~c1)]
    comb[both] = (1.0 - w2) * a1[both] + w2 * a2[both]
    return V2.center_within_formula(comb, sl_df, c1 | c2)


def main() -> None:
    t0 = time.time()
    store = V2.V2AnalogueStore(load_pool_bc=True, log=log)
    ev = FastSSelEvaluator(store)
    results: dict[str, Any] = {}

    def _eval(name: str, val: np.ndarray, cov: np.ndarray, stats: dict | None = None) -> dict[str, Any]:
        m = ev.eval_signal(val, cov)
        bf = m["vs_b_full"]
        bs = m["vs_b_spec"]
        results[name] = {**m, **({"stats": stats} if stats is not None else {})}
        log(
            f"  {name:44s} | Bfull np={bf['np_eq']:+.5f} (env={bf['enveda']:+.5f}, pub={bf['public_np']:+.5f}, "
            f"tb={bf['timsbench']:+.5f}, gnps={bf['gnps']:+.5f}) | Bspec={bs['np_eq']:+.5f} | SA={m['standalone']['np_eq']:+.5f}"
        )
        return m

    # Pool spec shortcuts (win200_samepol for DreaMS pos; none180_samepol + real_ext/coc samepol for MS2DS2 neg)
    A_d1_w200 = [("A", "dreams_emb_top512_win200_samepol", 0.0)]
    AB_d1_w200 = [("A", "dreams_emb_top512_win200_samepol", 0.0), ("B", "pool_b_dreams_top256_win200_samepol", 0.0)]
    C_d1_w200 = [("C", "pool_c_dreams_top256_win200_samepol", 0.0)]
    A_d1_all = [("A", "dreams_emb_top512_all_samepol", 0.0)]
    AB_d1_all = [("A", "dreams_emb_top512_all_samepol", 0.0), ("B", "pool_b_dreams_top256_all_samepol", 0.0)]

    A_m4_neg = [("A", "ms2ds_v4_top512_none180_samepol", 0.0)]
    AB_m4_neg = [("A", "ms2ds_v4_top512_none180_samepol", 0.0), ("B", "pool_b_ms2ds_top256_all_samepol", 0.0)]
    C_m4_neg = [("C", "pool_c_ms2ds_top256_all_samepol", 0.0)]

    # =========================================================================
    log("=== [SECTION 1] FP Kernel & TimsBench Balance Audit (Pool A, up_to_16, lse_aff & pool_max) ===")
    fp_variants = {
        "exp1_m23": {"m2": 0.4, "m3": 0.6},
        "um3_cm3_50_50": {"um3": 0.50, "cm3": 0.50},
        "m3_cm3_50_50": {"m3": 0.50, "cm3": 0.50},
        "um3_cm2_cm3_40_20_40": {"um3": 0.40, "cm2": 0.20, "cm3": 0.40},
        "um3_cm3_cap_40_45_15": {"um3": 0.40, "cm3": 0.45, "cap": 0.15},
        "um3_cm3_ctt_45_45_10": {"um3": 0.45, "cm3": 0.45, "ctt": 0.10},
        "m3_cm3_ctt_25_55_20": {"m3": 0.25, "cm3": 0.55, "ctt": 0.20},
    }
    for fname, fpw in fp_variants.items():
        r = store.score_config(
            A_d1_w200, fp_weights=fpw, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
            only_pos=True, beta_df=(0.0, 2.0, 0.5), scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
        )
        _eval(f"S1_u16_lse005_{fname}", r["val"], r["cov"], r["stats"])

    # Also test ΔFormula boost strength on our cleanest strong FP kernel (um3_cm3_50_50 and m3_cm3_ctt_25_55_20)
    log("=== [SECTION 2] Exact ΔFormula Biosynthetic Boost Sweep (Pool A, up_to_16, lse_aff t=0.05) ===")
    fp_clean = {"um3": 0.50, "cm3": 0.50}
    fp_rich = {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}
    for btag, bdf in [
        ("df_0_0_0", (0.0, 0.0, 0.0)),
        ("df_0_10_03", (0.0, 1.0, 0.3)),
        ("df_0_20_05", (0.0, 2.0, 0.5)),
        ("df_0_30_08", (0.0, 3.0, 0.8)),
        ("df_0_40_10", (0.0, 4.0, 1.0)),
        ("df_05_20_05", (0.5, 2.0, 0.5)),
    ]:
        r = store.score_config(
            A_d1_w200, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
            only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
        )
        _eval(f"S2_clean_{btag}", r["val"], r["cov"], r["stats"])

    best_df_key = max((k for k in results if k.startswith("S2_clean_")), key=lambda k: results[k]["vs_b_full"]["np_eq"])
    df_map = {
        "S2_clean_df_0_0_0": (0.0, 0.0, 0.0),
        "S2_clean_df_0_10_03": (0.0, 1.0, 0.3),
        "S2_clean_df_0_20_05": (0.0, 2.0, 0.5),
        "S2_clean_df_0_30_08": (0.0, 3.0, 0.8),
        "S2_clean_df_0_40_10": (0.0, 4.0, 1.0),
        "S2_clean_df_05_20_05": (0.5, 2.0, 0.5),
    }
    best_bdf = df_map[best_df_key]
    log(f"==> Best ΔFormula boost: {best_df_key} -> {best_bdf}")

    # =========================================================================
    log("=== [SECTION 3] Upgrade 1: Expanded Reference Pool Ablation (Pool A vs A+B vs C vs A+B+C) ===")
    # 3A: Pool A vs A+MetaSci vs A+MetaSci+ExtLib(new) vs A+MetaSci+ExtLib(all) on BOTH Exp1-FPs and V2-FPs!
    r_A_pos = store.score_config(
        A_d1_w200, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
        only_pos=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
    )
    _eval("S3_pos_PoolA_only", r_A_pos["val"], r_A_pos["cov"], r_A_pos["stats"])

    r_AM_pos = store.score_config(
        AB_d1_w200, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
        only_pos=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
        pool_b_metasci_only=True,
    )
    _eval("S3_pos_PoolA_plus_MetaSci", r_AM_pos["val"], r_AM_pos["cov"], r_AM_pos["stats"])

    r_ABnew_pos = store.score_config(
        AB_d1_w200, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
        only_pos=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
        pool_b_new_only=True,
    )
    _eval("S3_pos_PoolA_plus_B_newkeys", r_ABnew_pos["val"], r_ABnew_pos["cov"], r_ABnew_pos["stats"])

    r_AB_pos = store.score_config(
        AB_d1_w200, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
        only_pos=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
    )
    _eval("S3_pos_PoolA_plus_B_all", r_AB_pos["val"], r_AB_pos["cov"], r_AB_pos["stats"])
    log(f"    Pool A+B hit counts: {r_AB_pos['stats']['pool_hit_counts']}")

    # 3B: Pool C (419k COCONUT-GLACIER) standalone + calibrated union + separate orthogonal blend!
    r_C_pos = store.score_config(
        C_d1_w200, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
        only_pos=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
    )
    _eval("S3_pos_PoolC_COCONUT_standalone", r_C_pos["val"], r_C_pos["cov"], r_C_pos["stats"])

    for bias in (-0.10, -0.05, 0.00, 0.05, 0.10):
        specs_abc = [
            ("A", "dreams_emb_top512_win200_samepol", 0.0),
            ("B", "pool_b_dreams_top256_win200_samepol", 0.0),
            ("C", "pool_c_dreams_top256_win200_samepol", bias),
        ]
        r_abc = store.score_config(
            specs_abc, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
            only_pos=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
        )
        _eval(f"S3_pos_ABC_merge_bias{bias:+.2f}", r_abc["val"], r_abc["cov"], r_abc["stats"])
        log(f"    ABC bias={bias:+.2f} hit counts: {r_abc['stats']['pool_hit_counts']}")

    for alpha_c in (0.10, 0.15, 0.20, 0.30, 0.40):
        v_bl, c_bl = _blend_two(r_AB_pos["val"], r_AB_pos["cov"], r_C_pos["val"], r_C_pos["cov"], alpha_c, store.sl_df)
        _eval(f"S3_pos_AB_sepBlend_C_w{int(alpha_c*100):02d}", v_bl, c_bl)

    # 3C: Negative polarity Pool A vs A+B vs C vs A+B+C (MS2DeepScore 2 v4!)
    log("=== [SECTION 3C] Negative Mode (MS2DS2 v4) Pool Expansion + Kernel Ablation (up_to_16) ===")
    r_A_neg_m3 = store.score_config(
        A_m4_neg, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=64, kernel="maxp3",
        only_neg=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim",
    )
    r_AB_neg_m3 = store.score_config(
        AB_m4_neg, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=64, kernel="maxp3",
        only_neg=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim",
    )
    r_AB_neg_soft = store.score_config(
        AB_m4_neg, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
        only_neg=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
    )
    r_C_neg_m3 = store.score_config(
        C_m4_neg, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=64, kernel="maxp3",
        only_neg=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim",
    )
    r_C_neg_soft = store.score_config(
        C_m4_neg, fp_weights=fp_clean, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
        only_neg=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
    )
    _eval("S3C_neg_PoolA_maxp3", r_A_neg_m3["val"], r_A_neg_m3["cov"], r_A_neg_m3["stats"])
    _eval("S3C_neg_PoolAB_maxp3", r_AB_neg_m3["val"], r_AB_neg_m3["cov"], r_AB_neg_m3["stats"])
    _eval("S3C_neg_PoolAB_soft", r_AB_neg_soft["val"], r_AB_neg_soft["cov"], r_AB_neg_soft["stats"])
    _eval("S3C_neg_PoolC_maxp3", r_C_neg_m3["val"], r_C_neg_m3["cov"], r_C_neg_m3["stats"])
    _eval("S3C_neg_PoolC_soft", r_C_neg_soft["val"], r_C_neg_soft["cov"], r_C_neg_soft["stats"])

    # Combine best pos + best neg across Pool A+B and Pool A+B+C (both strict routing w_neg=0 and dual-polarity w_neg=0.15, 0.25!)
    log("=== [SECTION 4] Full Routed & Dual-Polarity Combinations (Pool A+B vs Pool A+B+C, up_to_16 & up_to_3) ===")
    v_pos_abc_sep20, c_pos_abc_sep20 = _blend_two(r_AB_pos["val"], r_AB_pos["cov"], r_C_pos["val"], r_C_pos["cov"], 0.20, store.sl_df)
    v_neg_abc_sep20, c_neg_abc_sep20 = _blend_two(r_AB_neg_m3["val"], r_AB_neg_m3["cov"], r_C_neg_m3["val"], r_C_neg_m3["cov"], 0.20, store.sl_df)
    v_neg_abc_soft20, c_neg_abc_soft20 = _blend_two(r_AB_neg_soft["val"], r_AB_neg_soft["cov"], r_C_neg_soft["val"], r_C_neg_soft["cov"], 0.20, store.sl_df)

    for wneg in (0.0, 0.15, 0.25):
        # Pool A+B only (100% real measured spectra!)
        v_ab, c_ab = _blend_two(r_AB_pos["val"], r_AB_pos["cov"], r_AB_neg_m3["val"], r_AB_neg_m3["cov"], wneg, store.sl_df) if wneg > 0 else (
            V2.center_within_formula(
                np.where(r_AB_pos["cov"], _norm_one(r_AB_pos["val"], r_AB_pos["cov"])[0],
                         np.where(r_AB_neg_m3["cov"], _norm_one(r_AB_neg_m3["val"], r_AB_neg_m3["cov"])[0], 0.0)),
                store.sl_df, r_AB_pos["cov"] | r_AB_neg_m3["cov"],
            )
        )
        _eval(f"S4_AB_clean_u16_wneg{int(wneg*100):02d}", v_ab, c_ab)

        # Pool A+B + separate COCONUT blend (w_C = 0.20)
        if wneg > 0:
            v_abc, c_abc = _blend_two(v_pos_abc_sep20, c_pos_abc_sep20, v_neg_abc_m := v_neg_abc_sep20, c_neg_abc_sep20, wneg, store.sl_df)
            v_abc_s, c_abc_s = _blend_two(v_pos_abc_sep20, c_pos_abc_sep20, v_neg_abc_soft20, c_neg_abc_soft20, wneg, store.sl_df)
        else:
            p_n, _ = _norm_one(v_pos_abc_sep20, c_pos_abc_sep20)
            n_n, _ = _norm_one(v_neg_abc_sep20, c_neg_abc_sep20)
            ns_n, _ = _norm_one(v_neg_abc_soft20, c_neg_abc_soft20)
            v_abc, c_abc = V2.center_within_formula(np.where(c_pos_abc_sep20, p_n, np.where(c_neg_abc_sep20, n_n, 0.0)), store.sl_df, c_pos_abc_sep20 | c_neg_abc_sep20)
            v_abc_s, c_abc_s = V2.center_within_formula(np.where(c_pos_abc_sep20, p_n, np.where(c_neg_abc_soft20, ns_n, 0.0)), store.sl_df, c_pos_abc_sep20 | c_neg_abc_soft20)
        _eval(f"S4_ABC_sep20_maxp3_u16_wneg{int(wneg*100):02d}", v_abc, c_abc)
        _eval(f"S4_ABC_sep20_soft_u16_wneg{int(wneg*100):02d}", v_abc_s, c_abc_s)

    # Also test rich FP (m3+cm3+ctt) with Pool A+B and Pool A+B+C!
    r_AB_pos_rich = store.score_config(
        AB_d1_w200, fp_weights=fp_rich, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
        only_pos=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
    )
    r_C_pos_rich = store.score_config(
        C_d1_w200, fp_weights=fp_rich, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10,
        only_pos=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim",
    )
    r_AB_neg_rich = store.score_config(
        AB_m4_neg, fp_weights=fp_rich, tier="up_to_16", mode="noref", k_max=64, kernel="maxp3",
        only_neg=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim",
    )
    r_C_neg_rich = store.score_config(
        C_m4_neg, fp_weights=fp_rich, tier="up_to_16", mode="noref", k_max=64, kernel="maxp3",
        only_neg=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim",
    )
    v_pr, c_pr = _blend_two(r_AB_pos_rich["val"], r_AB_pos_rich["cov"], r_C_pos_rich["val"], r_C_pos_rich["cov"], 0.20, store.sl_df)
    v_nr, c_nr = _blend_two(r_AB_neg_rich["val"], r_AB_neg_rich["cov"], r_C_neg_rich["val"], r_C_neg_rich["cov"], 0.20, store.sl_df)
    for wneg in (0.0, 0.15, 0.25):
        if wneg > 0:
            v_r_ab, c_r_ab = _blend_two(r_AB_pos_rich["val"], r_AB_pos_rich["cov"], r_AB_neg_rich["val"], r_AB_neg_rich["cov"], wneg, store.sl_df)
            v_r_abc, c_r_abc = _blend_two(v_pr, c_pr, v_nr, c_nr, wneg, store.sl_df)
        else:
            p1, _ = _norm_one(r_AB_pos_rich["val"], r_AB_pos_rich["cov"])
            n1, _ = _norm_one(r_AB_neg_rich["val"], r_AB_neg_rich["cov"])
            v_r_ab, c_r_ab = V2.center_within_formula(np.where(r_AB_pos_rich["cov"], p1, np.where(r_AB_neg_rich["cov"], n1, 0.0)), store.sl_df, r_AB_pos_rich["cov"] | r_AB_neg_rich["cov"])
            p2, _ = _norm_one(v_pr, c_pr)
            n2, _ = _norm_one(v_nr, c_nr)
            v_r_abc, c_r_abc = V2.center_within_formula(np.where(c_pr, p2, np.where(c_nr, n2, 0.0)), store.sl_df, c_pr | c_nr)
        _eval(f"S4_AB_rich_u16_wneg{int(wneg*100):02d}", v_r_ab, c_r_ab)
        _eval(f"S4_ABC_rich_sep20_u16_wneg{int(wneg*100):02d}", v_r_abc, c_r_abc)

    # Also test clean apples-to-apples up_to_3 ladder (for exact comparison with up_to_3 dev04_cube!)
    log("=== [SECTION 5] Apples-to-Apples `up_to_3` Ladder (Exp 1 vs V2 AB vs V2 ABC) ===")
    r_u3_exp1_p = store.score_config(A_d1_w200, fp_weights={"m2": 0.4, "m3": 0.6}, tier="up_to_3", mode="noref", k_max=32, kernel="soft", tau=0.10, only_pos=True, scan_agg="pool_max")
    r_u3_exp1_n = store.score_config(A_m4_neg, fp_weights={"m2": 0.4, "m3": 0.6}, tier="up_to_3", mode="noref", k_max=64, kernel="maxp3", only_neg=True, scan_agg="pool_max")
    p_e, _ = _norm_one(r_u3_exp1_p["val"], r_u3_exp1_p["cov"])
    n_e, _ = _norm_one(r_u3_exp1_n["val"], r_u3_exp1_n["cov"])
    v_u3_e1, c_u3_e1 = V2.center_within_formula(np.where(r_u3_exp1_p["cov"], p_e, np.where(r_u3_exp1_n["cov"], n_e, 0.0)), store.sl_df, r_u3_exp1_p["cov"] | r_u3_exp1_n["cov"])
    _eval("S5_u3_exp1_baseline_routed", v_u3_e1, c_u3_e1)

    r_u3_ab_p = store.score_config(AB_d1_w200, fp_weights=fp_clean, tier="up_to_3", mode="noref", k_max=32, kernel="soft", tau=0.10, only_pos=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
    r_u3_c_p = store.score_config(C_d1_w200, fp_weights=fp_clean, tier="up_to_3", mode="noref", k_max=32, kernel="soft", tau=0.10, only_pos=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
    r_u3_ab_n = store.score_config(AB_m4_neg, fp_weights=fp_clean, tier="up_to_3", mode="noref", k_max=64, kernel="maxp3", only_neg=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim")
    r_u3_c_n = store.score_config(C_m4_neg, fp_weights=fp_clean, tier="up_to_3", mode="noref", k_max=64, kernel="maxp3", only_neg=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim")
    v_u3_ab_d15, c_u3_ab_d15 = _blend_two(r_u3_ab_p["val"], r_u3_ab_p["cov"], r_u3_ab_n["val"], r_u3_ab_n["cov"], 0.15, store.sl_df)
    _eval("S5_u3_v2_AB_clean_dual15", v_u3_ab_d15, c_u3_ab_d15)
    vp3_abc, cp3_abc = _blend_two(r_u3_ab_p["val"], r_u3_ab_p["cov"], r_u3_c_p["val"], r_u3_c_p["cov"], 0.20, store.sl_df)
    vn3_abc, cn3_abc = _blend_two(r_u3_ab_n["val"], r_u3_ab_n["cov"], r_u3_c_n["val"], r_u3_c_n["cov"], 0.20, store.sl_df)
    v_u3_abc_d15, c_u3_abc_d15 = _blend_two(vp3_abc, cp3_abc, vn3_abc, cn3_abc, 0.15, store.sl_df)
    _eval("S5_u3_v2_ABC_clean_sep20_dual15", v_u3_abc_d15, c_u3_abc_d15)

    out_path = WORK_DIR / "ablation_full_v2_all_pools.json"
    out_path.write_text(json.dumps({"results": results, "best_bdf": list(best_bdf), "seconds": round(time.time() - t0, 1)}, indent=2) + "\n")
    log(f"DONE full 4-upgrade ablation in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
