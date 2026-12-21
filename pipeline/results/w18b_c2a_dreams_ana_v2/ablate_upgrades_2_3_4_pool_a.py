#!/usr/bin/env python3
"""Fast S_sel OOF ΔNLL ablation of Upgrades 2 (Count-Morgan r=2/3 + TT + AP),
3 (Exact ΔFormula Mass-Shift Verification), and 4 (Weighted LogSumExp up_to_16 + Dual-Polarity Merge)
on Pool A (`combined.parquet`) — runs while Colab embeds Pool B + Pool C!

Strict locks: DEV_DATASETS folds 0-4, S_sel (70% selection split), 0 CASMI / 0 sealed_1_3 reads.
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

from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w18b_c2a_dreams_ana_v2 import score_dreams_ana_v2 as V2  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_dreams_ana_v2"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def align_sl_to_universe(store: V2.V2AnalogueStore, U: OS.Universe) -> np.ndarray:
    sl = store.sl_df
    key_to_i = {
        (str(d), str(m), str(k), int(r)): i
        for i, (d, m, k, r) in enumerate(
            zip(sl["dataset"], sl["molecule_id"], sl["key"], sl["orig_row"])
        )
    }
    ur = U.rows
    out = np.empty(len(ur), dtype=np.int64)
    for j, (d, m, k, r) in enumerate(
        zip(ur["dataset"], ur["molecule_id"], ur["key"], ur["orig_row"])
    ):
        idx = key_to_i.get((str(d), str(m), str(k), int(r)), -1)
        if idx < 0:
            raise KeyError(f"Missing S_sel row in sl_df: {(d, m, k, r)}")
        out[j] = idx
    return out


class FastSSelEvaluator:
    def __init__(self, store: V2.V2AnalogueStore) -> None:
        self.U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
        assert self.U.provenance["n_external_check_rows_loaded"] == 0
        self.sc = OS.Scorecard(self.U, log=lambda *a: None)
        self.sl_idx_of_u = align_sl_to_universe(store, self.U)

        chans_bf, off_bf = self.sc.basis("B_full")
        chans_bs, _ = self.sc.basis("B_spec")
        self.b_full_X = np.column_stack([self.sc.feat(c, "native") for c in chans_bf])
        self.b_full_off = self.sc.feat(off_bf, "native")
        self.b_spec_X = np.column_stack([self.sc.feat(c, "native") for c in chans_bs])
        self.ds_u = self.U.mol_dataset
        self.folds_u = self.U.mol_fold
        self.non_tb = self.ds_u != "timsbench_plant_standards"

        self.b_full_ref = np.zeros(self.U.n_molecules)
        self.b_spec_ref = np.zeros(self.U.n_molecules)
        for f in OS.DEV_FOLDS:
            te_g = self.folds_u == f
            tr_g = (~te_g) & self.non_tb
            tr_r, tr_p, tr_a = OS._sub_groups(self.U.group_ptr, self.U.answer_idx, tr_g)
            te_r, te_p, te_a = OS._sub_groups(self.U.group_ptr, self.U.answer_idx, te_g)
            w_bs = OS.conditional_logit_fit(self.b_spec_X[tr_r], tr_p, tr_a, nonneg=True)
            self.b_spec_ref[te_g] = OS.conditional_logit_nll(w_bs, self.b_spec_X[te_r], te_p, te_a)
            w_bf = OS.conditional_logit_fit(self.b_full_X[tr_r], tr_p, tr_a, offset=self.b_full_off[tr_r], nonneg=True)
            self.b_full_ref[te_g] = OS.conditional_logit_nll(w_bf, self.b_full_X[te_r], te_p, te_a, offset=self.b_full_off[te_r])

        # Identify neg-only NP molecules for diagnostic
        mols = self.U.molecules
        self.is_env = self.ds_u == "enveda_natural_products"
        self.is_pub = self.ds_u == "public_natural_products"
        self.is_tb = self.ds_u == "timsbench_plant_standards"
        self.is_gnps = self.ds_u == "gnps_timstof_stress"
        self.is_np_neg = (self.is_env | self.is_pub) & (~mols["has_pos_query"].to_numpy(dtype=bool)) & mols["has_neg_query"].to_numpy(dtype=bool)
        self.is_np_dual = (self.is_env | self.is_pub) & mols["has_pos_query"].to_numpy(dtype=bool) & mols["has_neg_query"].to_numpy(dtype=bool)

    def eval_signal(self, sl_vals: np.ndarray, sl_cov: np.ndarray | None = None) -> dict[str, Any]:
        # Standardize globally on covered rows so regularization scale is identical across signals
        if sl_cov is not None and sl_cov.any():
            sd = float(np.std(sl_vals[sl_cov]))
            s_scaled = sl_vals / max(sd, 1e-12)
        else:
            sd = float(np.std(sl_vals))
            s_scaled = sl_vals / max(sd, 1e-12)
        u_vals = s_scaled[self.sl_idx_of_u].astype(np.float64)
        X_bf = np.column_stack([self.b_full_X, u_vals])
        X_bs = np.column_stack([self.b_spec_X, u_vals])
        X_sa = u_vals[:, None]

        bf_new = np.zeros(self.U.n_molecules)
        bs_new = np.zeros(self.U.n_molecules)
        sa_new = np.zeros(self.U.n_molecules)
        bf_w = []
        for f in OS.DEV_FOLDS:
            te_g = self.folds_u == f
            tr_g = (~te_g) & self.non_tb
            tr_r, tr_p, tr_a = OS._sub_groups(self.U.group_ptr, self.U.answer_idx, tr_g)
            te_r, te_p, te_a = OS._sub_groups(self.U.group_ptr, self.U.answer_idx, te_g)
            w_sa = OS.conditional_logit_fit(X_sa[tr_r], tr_p, tr_a, nonneg=True)
            sa_new[te_g] = OS.conditional_logit_nll(w_sa, X_sa[te_r], te_p, te_a)
            w_bs = OS.conditional_logit_fit(X_bs[tr_r], tr_p, tr_a, nonneg=True)
            bs_new[te_g] = OS.conditional_logit_nll(w_bs, X_bs[te_r], te_p, te_a)
            w_bf = OS.conditional_logit_fit(X_bf[tr_r], tr_p, tr_a, offset=self.b_full_off[tr_r], nonneg=True)
            bf_new[te_g] = OS.conditional_logit_nll(w_bf, X_bf[te_r], te_p, te_a, offset=self.b_full_off[te_r])
            bf_w.append(float(w_bf[-1]))

        d_bf = self.b_full_ref - bf_new
        d_bs = self.b_spec_ref - bs_new
        # Null uniform NLL for standalone
        k_sizes = np.diff(self.U.group_ptr)
        d_sa = np.log(k_sizes.astype(np.float64)) - sa_new

        def _agg(d: np.ndarray) -> dict[str, float]:
            env = float(d[self.is_env].mean())
            pub = float(d[self.is_pub].mean())
            return {
                "np_eq": round(0.5 * (env + pub), 5),
                "enveda": round(env, 5),
                "public_np": round(pub, 5),
                "timsbench": round(float(d[self.is_tb].mean()), 5),
                "gnps": round(float(d[self.is_gnps].mean()), 5),
                "np_neg_only": round(float(d[self.is_np_neg].mean()), 5) if self.is_np_neg.any() else 0.0,
                "np_dual": round(float(d[self.is_np_dual].mean()), 5) if self.is_np_dual.any() else 0.0,
            }

        return {
            "vs_b_full": _agg(d_bf),
            "vs_b_spec": _agg(d_bs),
            "standalone": _agg(d_sa),
            "mean_bf_weight": round(float(np.mean(bf_w)), 4),
        }


def main() -> None:
    t0 = time.time()
    store = V2.V2AnalogueStore(load_pool_bc=False, log=log)
    ev = FastSSelEvaluator(store)
    results: dict[str, Any] = {}

    pool_d1_w200 = [("A", "dreams_emb_top512_win200_samepol", 0.0)]
    pool_d1_all = [("A", "dreams_emb_top512_all_samepol", 0.0)]
    pool_m4_n180 = [("A", "ms2ds_v4_top512_none180_samepol", 0.0)]

    def _run_and_log(name: str, res_pos: dict[str, Any], res_neg: dict[str, Any] | None = None, w_neg_both: float = 0.0) -> None:
        if res_neg is None:
            val, cov = res_pos["val"], res_pos["cov"]
        else:
            sp = res_pos["val"] / max(float(np.std(res_pos["val"][res_pos["cov"]])) if res_pos["cov"].any() else 1.0, 1e-12)
            sn = res_neg["val"] / max(float(np.std(res_neg["val"][res_neg["cov"]])) if res_neg["cov"].any() else 1.0, 1e-12)
            cp, cn = res_pos["cov"], res_neg["cov"]
            comb = np.zeros_like(sp)
            both = cp & cn
            comb[cp & (~cn)] = sp[cp & (~cn)]
            comb[cn & (~cp)] = sn[cn & (~cp)]
            comb[both] = sp[both] if w_neg_both <= 0.0 else ((1.0 - w_neg_both) * sp[both] + w_neg_both * sn[both])
            val, cov = V2.center_within_formula(comb, store.sl_df, cp | cn)
        m = ev.eval_signal(val, cov)
        bf = m["vs_b_full"]
        bs = m["vs_b_spec"]
        results[name] = {**m, "stats_pos": res_pos["stats"]}
        log(
            f"  {name:40s} | Bfull np={bf['np_eq']:+.5f} (env={bf['enveda']:+.5f}, pub={bf['public_np']:+.5f}, "
            f"tb={bf['timsbench']:+.5f}, gnps={bf['gnps']:+.5f}, dual={bf['np_dual']:+.5f}) | "
            f"Bspec={bs['np_eq']:+.5f} | SA={m['standalone']['np_eq']:+.5f} [{res_pos['stats']['seconds']:.1f}s]"
        )

    # =========================================================================
    log("=== [Upgrade 2] Structural Affinity Kernel Ablation (Pool A, DreaMS pos win200, up_to_3) ===")
    fp_configs = [
        ("U2_exp1_bin_m2_only", {"m2": 1.0}),
        ("U2_exp1_bin_m3_only", {"m3": 1.0}),
        ("U2_exp1_bin_m23_40_60", {"m2": 0.4, "m3": 0.6}),
        ("U2_unhash_bin_um2_only", {"um2": 1.0}),
        ("U2_unhash_bin_um3_only", {"um3": 1.0}),
        ("U2_count_cm2_only", {"cm2": 1.0}),
        ("U2_count_cm3_only", {"cm3": 1.0}),
        ("U2_count_cm23_40_60", {"cm2": 0.4, "cm3": 0.6}),
        ("U2_count_cm23_25_75", {"cm2": 0.25, "cm3": 0.75}),
        ("U2_count_ctt_only", {"ctt": 1.0}),
        ("U2_count_cap_only", {"cap": 1.0}),
        ("U2_count_cm23_ctt_30_50_20", {"cm2": 0.30, "cm3": 0.50, "ctt": 0.20}),
        ("U2_count_cm23_cap_30_50_20", {"cm2": 0.30, "cm3": 0.50, "cap": 0.20}),
        ("U2_count_all4_25_45_15_15", {"cm2": 0.25, "cm3": 0.45, "ctt": 0.15, "cap": 0.15}),
        ("U2_count_all4_20_50_15_15", {"cm2": 0.20, "cm3": 0.50, "ctt": 0.15, "cap": 0.15}),
        ("U2_hybrid_bin_cnt_m3_cm3_ctt", {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}),
    ]
    for name, fpw in fp_configs:
        r = store.score_config(pool_d1_w200, fp_weights=fpw, tier="up_to_3", mode="noref", k_max=32, kernel="soft", tau=0.10, only_pos=True)
        _run_and_log(name, r)

    # Pick best FP config for Upgrade 3 & 4 tests
    best_u2_name = max((k for k in results if k.startswith("U2_")), key=lambda k: results[k]["vs_b_full"]["np_eq"])
    best_u2_fpw = dict(fp_configs)[best_u2_name]
    log(f"==> Best U2 kernel on S_sel B_full: {best_u2_name} ({best_u2_fpw})")

    # =========================================================================
    log("=== [Upgrade 3] Exact Biochemical ΔFormula Mass-Shift Verification (Pool A, up_to_3 & up_to_16) ===")
    df_configs = [
        ("U3_off_0_0_0", (0.0, 0.0, 0.0)),
        ("U3_iso_only_1_0_0", (1.0, 0.0, 0.0)),
        ("U3_iso_only_2_0_0", (2.0, 0.0, 0.0)),
        ("U3_biosyn_only_0_1_03", (0.0, 1.0, 0.3)),
        ("U3_mild_10_05_02", (1.0, 0.5, 0.2)),
        ("U3_med_20_10_03", (2.0, 1.0, 0.3)),
        ("U3_strong_30_15_05", (3.0, 1.5, 0.5)),
        ("U3_sharp_50_20_05", (5.0, 2.0, 0.5)),
        ("U3_k64_med_20_10_03", (2.0, 1.0, 0.3)),
    ]
    for name, bdf in df_configs:
        km = 64 if "k64" in name else 32
        r = store.score_config(pool_d1_w200, fp_weights=best_u2_fpw, tier="up_to_3", mode="noref", k_max=km, kernel="soft", tau=0.10, only_pos=True, beta_df=bdf)
        _run_and_log(name, r)
        if bdf != (0.0, 0.0, 0.0):
            tc = r["stats"]["df_tier_counts"]
            tot_t = max(sum(tc), 1)
            if name == "U3_med_20_10_03":
                log(f"    [ΔFormula match rates] tier0(ΔF=0)={tc[0]/tot_t:.3%}, tier1(1-step)={tc[1]/tot_t:.3%}, tier2(2-step)={tc[2]/tot_t:.3%}, other={tc[3]/tot_t:.3%}")

    # Also test ΔFormula on K=64 + all_samepol (no mass window!) where ΔFormula can reject distant-mass noise
    for name, bdf in [("U3_all_off", (0.0, 0.0, 0.0)), ("U3_all_med_20_10_03", (2.0, 1.0, 0.3)), ("U3_all_strong_40_20_05", (4.0, 2.0, 0.5))]:
        r = store.score_config(pool_d1_all, fp_weights=best_u2_fpw, tier="up_to_3", mode="noref", k_max=64, kernel="soft", tau=0.10, only_pos=True, beta_df=bdf)
        _run_and_log(name, r)

    best_u3_name = max((k for k in results if k.startswith("U3_") and "_all_" not in k), key=lambda k: results[k]["vs_b_full"]["np_eq"])
    best_bdf = dict(df_configs)[best_u3_name]
    log(f"==> Best U3 ΔFormula boost on win200: {best_u3_name} (beta_df={best_bdf})")

    # =========================================================================
    log("=== [Upgrade 4] Weighted LogSumExp Multi-Spectrum Aggregation (up_to_16) & Dual-Polarity Merge ===")
    scan_configs = [
        ("U4_u3_poolmax_exp1_bin", "up_to_3", {"m2": 0.4, "m3": 0.6}, (0.0, 0.0, 0.0), "pool_max", 0.10, "uniform"),
        ("U4_u16_poolmax_exp1_bin", "up_to_16", {"m2": 0.4, "m3": 0.6}, (0.0, 0.0, 0.0), "pool_max", 0.10, "uniform"),
        ("U4_u16_poolmax_bestU2U3", "up_to_16", best_u2_fpw, best_bdf, "pool_max", 0.10, "uniform"),
        ("U4_u16_mean_wf_unif", "up_to_16", best_u2_fpw, best_bdf, "mean_wf", 1e9, "uniform"),
        ("U4_u16_mean_wf_pkad", "up_to_16", best_u2_fpw, best_bdf, "mean_wf", 1e9, "peak_adduct"),
        ("U4_u16_mean_wf_topsim", "up_to_16", best_u2_fpw, best_bdf, "mean_wf", 1e9, "topsim"),
        ("U4_u16_lse_aff_t005_unif", "up_to_16", best_u2_fpw, best_bdf, "lse_aff", 0.05, "uniform"),
        ("U4_u16_lse_aff_t010_unif", "up_to_16", best_u2_fpw, best_bdf, "lse_aff", 0.10, "uniform"),
        ("U4_u16_lse_aff_t010_pkad", "up_to_16", best_u2_fpw, best_bdf, "lse_aff", 0.10, "peak_adduct"),
        ("U4_u16_lse_aff_t010_topsim", "up_to_16", best_u2_fpw, best_bdf, "lse_aff", 0.10, "topsim"),
        ("U4_u16_lse_aff_t020_topsim", "up_to_16", best_u2_fpw, best_bdf, "lse_aff", 0.20, "topsim"),
        ("U4_u16_lse_wf_t005_unif", "up_to_16", best_u2_fpw, best_bdf, "lse_wf", 0.05, "uniform"),
        ("U4_u16_lse_wf_t010_unif", "up_to_16", best_u2_fpw, best_bdf, "lse_wf", 0.10, "uniform"),
        ("U4_u16_lse_wf_t010_topsim", "up_to_16", best_u2_fpw, best_bdf, "lse_wf", 0.10, "topsim"),
    ]
    u4_pos_cache: dict[str, dict[str, Any]] = {}
    for name, tier, fpw, bdf, sagg, stau, swm in scan_configs:
        r = store.score_config(
            pool_d1_w200, fp_weights=fpw, tier=tier, mode="noref", k_max=32, kernel="soft", tau=0.10,
            only_pos=True, beta_df=bdf, scan_agg=sagg, scan_tau=stau, scan_weight_mode=swm,
        )
        u4_pos_cache[name] = r
        _run_and_log(name, r)

    # Now test Negative MS2DS2 v4 + Balanced Dual-Polarity Merge on up_to_16!
    log("=== [Upgrade 4B] Negative MS2DS2 v4 (Count FPs + LogSumExp) & Balanced Dual-Polarity Merge (up_to_16) ===")
    neg_exp1 = store.score_config(pool_m4_n180, fp_weights={"m2": 0.4, "m3": 0.6}, tier="up_to_16", mode="noref", k_max=64, kernel="maxp3", only_neg=True, scan_agg="pool_max")
    neg_v2_pm = store.score_config(pool_m4_n180, fp_weights=best_u2_fpw, tier="up_to_16", mode="noref", k_max=64, kernel="maxp3", only_neg=True, beta_df=best_bdf, scan_agg="pool_max")
    neg_v2_lse = store.score_config(pool_m4_n180, fp_weights=best_u2_fpw, tier="up_to_16", mode="noref", k_max=64, kernel="maxp3", only_neg=True, beta_df=best_bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim")

    best_u4_pos_name = max((k for k in u4_pos_cache if k.startswith("U4_u16_") and "exp1" not in k), key=lambda k: results[k]["vs_b_full"]["np_eq"])
    log(f"==> Best U4 pos config on up_to_16: {best_u4_pos_name}")
    best_u4_pos = u4_pos_cache[best_u4_pos_name]

    _run_and_log("U4B_exp1_routed_u16_wneg0", u4_pos_cache["U4_u16_poolmax_exp1_bin"], neg_exp1, w_neg_both=0.0)
    for w_neg in (0.0, 0.15, 0.25, 0.35):
        _run_and_log(f"U4B_v2_routed_pm_wneg{int(w_neg*100):02d}", best_u4_pos, neg_v2_pm, w_neg_both=w_neg)
        _run_and_log(f"U4B_v2_routed_lse_wneg{int(w_neg*100):02d}", best_u4_pos, neg_v2_lse, w_neg_both=w_neg)

    out_path = WORK_DIR / "ablation_u234_pool_a.json"
    out_path.write_text(json.dumps({"results": results, "seconds": round(time.time() - t0, 1)}, indent=2) + "\n")
    log(f"DONE Pool-A U2/U3/U4 ablation in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
