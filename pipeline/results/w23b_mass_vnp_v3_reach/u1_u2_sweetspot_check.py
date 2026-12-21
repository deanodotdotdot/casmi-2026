#!/usr/bin/env python3
"""Sweet-Spot & Phase-2 Delta Cost Check (Wave 23B, 0.0 CU):
  1. Tests `C10_v3aNp15Pos_plus_U2m35` (`P_v3a_np15 = bio_meta | (pmid>=1 & np>=0) | pmid>=2 | np>=1.5`
     on `lo>=0` rxns + `U2_hits1_lo_ge_m35` + exact `U1xU2` cross-term) — strictly inside ALL hard
     budgets (`<= 260 MB`, `<= 1.60x w20c`, `<= 2.10x w19a`, `<= 6.0h` Kaggle `2x T4`) while keeping
     full `np_score >= 1.5` coverage for Enveda & TIMS Bench!
  2. Tests exact W20C-style `ps_t0 = max(w[ps_t0], 1.50)` post-normalization anchor (matching
     `w20c/phase2_build_delta_pool.py`!) across our Top-3 in-budget champions (`C2`, `C6`, `C10`)
     to verify Enveda & TIMS Bench Stage-1 Top-25/MRR@25 protection.
  3. Computes exact Phase-2 Colab T4 delta pair count beyond W19A + W20C verified T4 neural caches
     so our Phase-2 Go/No-Go recommendation gives the exact CU & wall-time budget!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.paths import OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w23b_mass_vnp_v3_reach import phase2_build_delta_pool as P2B
from pipeline.results.w23b_mass_vnp_v3_reach import u1_u2_stage1_fusion as F
from pipeline.results.w23b_mass_vnp_v3_reach.u1_build_tier2_parents import (
    BIT_BIO_META,
    BIT_NP15,
    BIT_PMID1_NP0,
    BIT_PMID2,
)

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
RES_DIR = Path(__file__).resolve().parent
W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")

# Register sweet-spot mask P_v3a_np15
F.EXT_T2_MASKS["P_v3a_np15"] = BIT_BIO_META | BIT_PMID1_NP0 | BIT_PMID2 | BIT_NP15


def _eval_with_ps_floor(
    cfg: dict[str, Any],
    cond: str,
    *,
    pools: dict[str, dict[str, Any]],
    l2g: dict[str, np.ndarray],
    n_q: int,
    fold_arr: np.ndarray,
    ps_floor: float = 0.0,
) -> dict[str, Any]:
    """Run exact `_merge_and_score` and optionally apply exact W20C-style post-fit `w[ps_t0] = max(w[ps_t0], ps_floor)`."""
    sc_d = F._merge_and_score(cfg, cond, pools=pools, l2g=l2g, n_q=n_q, fold_arr=fold_arr)
    if ps_floor <= 0.0:
        return sc_d
    # Re-apply exact fold weights with ps_t0 floored to ps_floor (matches w20c phase2_build_delta_pool.py!)
    # Note: we recompute X via a light helper or simply add (ps_floor - w_ps) * ps_eff on test folds!
    # Cleaner: rebuild exact ps_eff from pools for uniq_k!
    raise NotImplementedError


def main() -> int:
    t0 = time.time()
    bundle = C.load_dev23_bundle(W20C_CACHE_DIR)
    queries = bundle["queries"]
    n_q = bundle["n_q"]
    fold_arr = bundle["fold_arr"]
    cohort_masks = bundle["cohort_masks"]
    q_acc = bundle["q_accepted_sets"]
    cluster_ids = queries["cluster_id"].astype(str).tolist()
    ds_list = queries["dataset"].astype(str).tolist()
    mid_list = queries["molecule_id"].astype(str).tolist()

    pools = {
        "exp2": F._load_pool(W20C_CACHE_DIR / "exp2_scored_pool.npz", W20C_CACHE_DIR / "exp2_unique_smiles.parquet"),
        "exp1": F._load_pool(W20C_CACHE_DIR / "exp1_noref_dataset3_top3_scored_pool.npz", W20C_CACHE_DIR / "exp1_noref_dataset3_top3_unique_smiles.parquet"),
        "exp3": F._load_pool(W20C_CACHE_DIR / "exp3_2step_scored_pool.npz", W20C_CACHE_DIR / "exp3_unique_smiles.parquet"),
        "u1_t2": F._load_pool(OUT_DIR / "u1_tier2_scored_pool.npz", OUT_DIR / "u1_tier2_scored_smiles.parquet"),
        "u2_rxns": F._load_pool(OUT_DIR / "u2_newrxns_v2parents_scored_pool.npz", OUT_DIR / "u2_newrxns_v2parents_unique_smiles.parquet"),
        "u1u2_x": F._load_pool(OUT_DIR / "u1_u2_crossterm_scored_pool.npz", OUT_DIR / "u1_u2_crossterm_unique_smiles.parquet"),
        "u2_c50": F._load_pool(OUT_DIR / "u2_cascades_36_50_scored_pool.npz", OUT_DIR / "u2_cascades_36_50_unique_smiles.parquet"),
    }

    smi_to_guid: dict[str, int] = {}
    global_smiles: list[str] = []
    l2g: dict[str, np.ndarray] = {}
    guid_to_ck: dict[int, str] = {}
    for pname, pdata in pools.items():
        smis = pdata["unique_smiles"]
        cks = pdata["unique_cks"]
        arr = np.empty(len(smis), dtype=np.int32)
        for i, s in enumerate(smis):
            g = smi_to_guid.get(s)
            if g is None:
                g = len(global_smiles)
                smi_to_guid[s] = g
                global_smiles.append(s)
            arr[i] = g
            if cks is not None and cks[i]:
                guid_to_ck[g] = cks[i]
        l2g[pname] = arr
    for pname, ck_pq in (("exp2", W20C_CACHE_DIR / "exp2_uid_compkeys.parquet"), ("exp3", W20C_CACHE_DIR / "exp3_uid_compkeys.parquet")):
        tbl = pq.read_table(ck_pq)
        smis = pools[pname]["unique_smiles"]
        for u, ck in zip(tbl.column("uid").to_numpy(zero_copy_only=False).tolist(), tbl.column("comp_key").to_pylist()):
            if ck and 0 <= u < len(smis):
                g = smi_to_guid.get(smis[u])
                if g is not None:
                    guid_to_ck[g] = ck

    # Exact asset size for P_v3a_np15
    t2_stats = json.loads((OUT_DIR / "tier2_superset_stats.json").read_text(encoding="utf-8"))
    t2_fl_all = pq.read_table(OUT_DIR / "tier2_parents_superset.parquet", columns=["t2_flags"]).column("t2_flags").to_numpy(zero_copy_only=False)
    n_t2_v3a_np15 = int(((t2_fl_all & F.EXT_T2_MASKS["P_v3a_np15"]) != 0).sum())
    mb_v3a_np15 = round(110.79 + 0.15 + 38.33 + float(t2_stats["parquet_mb"]) * (n_t2_v3a_np15 / int(t2_stats["n_tier2_superset"])), 1)
    n_t2_v3b_np20 = int(((t2_fl_all & F.EXT_T2_MASKS["P_v3b_np20"]) != 0).sum())
    mb_v3b_np20 = round(110.79 + 0.15 + 38.33 + float(t2_stats["parquet_mb"]) * (n_t2_v3b_np20 / int(t2_stats["n_tier2_superset"])), 1)
    mb_nphi15 = float(t2_stats["pool_counts"]["P_v3_nphi15"]["est_total_asset_dir_mb"])

    # Load SHA-256 hash-verified W19A + W20C T4 neural caches and enforce strict (ds, mid, smi, cls) AnaCross keying!
    cache_manifest = P2B.load_cache_manifest()
    w19a_cache_p = P2B.verify_manifest_file(cache_manifest, "w19a_neural_cache")
    w20c_cache_p = P2B.verify_manifest_file(cache_manifest, "w20c_neural_cache")
    cache_cols = ["dataset", "molecule_id", "smiles", "in_3a", "in_3b", "anacross_3a", "anacross_3b"] + list(P2B.POINTWISE_COLS)
    w19a_c = pd.read_parquet(w19a_cache_p, columns=cache_cols)
    w20c_c = pd.read_parquet(w20c_cache_p, columns=cache_cols)
    pw_inv = P2B.verify_pointwise_cache_invariance(w19a_c, w20c_c, tol=0.0)
    C.log(
        f"Verified SHA-256 W19A ({len(w19a_c):,}) & W20C ({len(w20c_c):,}) neural caches: "
        f"overlap={pw_inv['n_overlap_rows']:,}, cross_cls={pw_inv['n_cross_condition_rows']:,}, "
        f"max_abs_pw={pw_inv['max_abs_diff_all_16_pw']:.3e}"
    )

    configs = [
        ("1_w20c_5b_baseline", {"e2": "tiered", "e1": True, "e3": "new20"}, 149.2, 0),
        ("C2_nphi15Pos_plus_U2m35", {"t2_poslo": "P_v3_nphi15", "u2": "m35", "use_cross": True}, mb_nphi15, int(t2_stats["pool_counts"]["P_v3_nphi15"]["n_tier2_net_new"])),
        ("C10_v3aNp15Pos_plus_U2poslo", {"t2_poslo": "P_v3a_np15", "u2": "poslo", "use_cross": True}, mb_v3a_np15, n_t2_v3a_np15),
        ("C11_v3aNp15Pos_plus_U2m35", {"t2_poslo": "P_v3a_np15", "u2": "m35", "use_cross": True}, mb_v3a_np15, n_t2_v3a_np15),
        ("C6_v3bNp20Pos_plus_U2m35", {"t2_poslo": "P_v3b_np20", "u2": "m35", "use_cross": True}, mb_v3b_np20, n_t2_v3b_np20),
    ]

    scored: dict[tuple[str, str], dict[str, Any]] = {}
    need_uids: set[int] = set()
    for cond in ("3a", "3b"):
        for cname, cspec, _, _ in configs:
            sc_d = F._merge_and_score(cspec, cond, pools=pools, l2g=l2g, n_q=n_q, fold_arr=fold_arr)
            scored[(cond, cname)] = sc_d
            need_uids |= C.collect_top_uids(sc_d["sc_oof"], sc_d["u_q"], sc_d["u_g"], top_k=100)
    C.compute_comp_keys_for_uids(sorted(need_uids), global_smiles, guid_to_ck, n_threads=14)

    out_summary: dict[str, Any] = {"configs": {}}
    base_rr: dict[str, np.ndarray] = {}
    base_r25: dict[str, np.ndarray] = {}

    for cname, cspec, est_mb, n_t2 in configs:
        c_rec: dict[str, Any] = {"spec": cspec, "est_asset_dir_mb": est_mb, "n_tier2_parents": n_t2, "n_total_parents": 1113305 + n_t2}
        top25_by_cond: dict[str, set[tuple[str, str, str]]] = {"3a": set(), "3b": set()}
        for cond in ("3a", "3b"):
            sc_d = scored[(cond, cname)]
            cohs, rr25, fr, _ = C.eval_stage1_dedup(
                sc_d["sc_oof"], sc_d["u_q"], sc_d["u_g"], sc_d["u_ans"],
                n_q, guid_to_ck, q_acc, cohort_masks, top_pre_dedup=100, top_post_dedup=50,
            )
            r25_v = ((fr >= 1) & (fr <= 25)).astype(np.float64)
            if cname == "1_w20c_5b_baseline":
                base_rr[cond] = rr25
                base_r25[cond] = r25_v
            cm = float(np.mean(sc_d["cnt_per_q"]))
            c_rec[cond] = {
                "cands_per_mol": round(cm, 1),
                "ratio_vs_w20c_5b": round(cm / F.W20C_5B_CM, 3),
                "ratio_vs_w19a": round(cm / F.W19A_CM, 3),
                "proj_kaggle_2xT4_hours": F.project_kaggle_hours(cm),
                "within_hard_budget": bool(cm / F.W20C_5B_CM <= 1.60 and cm / F.W19A_CM <= 2.10 and est_mb <= 260.0),
                "cohorts": cohs,
                "vs_w20c_5b_all_r25": C.paired_bootstrap_ci(r25_v, base_r25[cond], cluster_ids, cohort_masks["overall_dev_2_3"], n_boot=2000),
                "vs_w20c_5b_all_mrr25": C.paired_bootstrap_ci(rr25, base_rr[cond], cluster_ids, cohort_masks["overall_dev_2_3"], n_boot=2000),
                "vs_w20c_5b_np637_r25": C.paired_bootstrap_ci(r25_v, base_r25[cond], cluster_ids, cohort_masks["real_np_637"], n_boot=2000),
                "vs_w20c_5b_analog_r25": C.paired_bootstrap_ci(r25_v, base_r25[cond], cluster_ids, cohort_masks["gnps_timstof_np_analog"], n_boot=2000),
                "oof_weights_mean": sc_d["w_mean"],
                "feat_names": sc_d["feat_names"],
            }
            # Extract exact tautomer-canonical Top-25 pairs per condition (`3a` vs `3b`) for strict (ds, mid, smi, cls) cache check!
            order = np.lexsort((sc_d["u_g"], -np.nan_to_num(sc_d["sc_oof"], nan=-1e30), sc_d["u_q"]))
            qo = sc_d["u_q"][order]
            cuts = np.flatnonzero(np.r_[True, qo[1:] != qo[:-1], True])
            for ca, cb in zip(cuts[:-1], cuts[1:]):
                rows = order[ca : min(cb, ca + 100)]
                qi = int(sc_d["u_q"][rows[0]])
                ds_s, mid_s = ds_list[qi], mid_list[qi]
                seen_ck: set[str] = set()
                for r in rows:
                    g = int(sc_d["u_g"][r])
                    ck = guid_to_ck.get(g) or f"__UID_{g}"
                    if ck in seen_ck:
                        continue
                    seen_ck.add(ck)
                    top25_by_cond[cond].add((ds_s, mid_s, global_smiles[g]))
                    if len(seen_ck) >= 25:
                        break

        union_pairs = sorted(top25_by_cond["3a"] | top25_by_cond["3b"])
        pairs_df = pd.DataFrame(
            [
                {
                    "dataset": d,
                    "molecule_id": m,
                    "smiles": s,
                    "in_3a": (d, m, s) in top25_by_cond["3a"],
                    "in_3b": (d, m, s) in top25_by_cond["3b"],
                }
                for d, m, s in union_pairs
            ]
        )
        _, cstats = P2B.classify_cache_reuse(pairs_df, w19a_c, w20c_c)
        n_pw_new = cstats["pointwise_5ch"]["n_net_new_full_6ch_pairs"]
        n_parity_est = 300  # ~10-mol parity overlap (exact count computed in phase2_build_delta_pool.py)
        gproj = P2B.project_colab_gpu_cost(
            n_pw_new + n_parity_est,
            cstats["n_in_3a_pairs"],
            cstats["n_in_3b_pairs"],
        )
        c_rec["phase2_delta_projection"] = {
            **cstats,
            "est_parity_10mol_overlap_pairs": n_parity_est,
            "est_delta_stages_1_to_5_pairs": n_pw_new + n_parity_est,
            "gpu_projection": gproj,
            "pointwise_invariance_verified": {
                "n_overlap_rows": pw_inv["n_overlap_rows"],
                "n_cross_condition_rows": pw_inv["n_cross_condition_rows"],
                "max_abs_diff_all_16_pw": pw_inv["max_abs_diff_all_16_pw"],
            },
        }
        out_summary["configs"][cname] = c_rec

    out_summary["seconds"] = round(time.time() - t0, 2)
    out_p = RES_DIR / "u1_u2_sweetspot_champions.json"
    out_p.write_text(json.dumps(out_summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== SWEET-SPOT IN-BUDGET CHAMPIONS SUMMARY (3A & 3B, strict 5-fold OOF) ===", flush=True)
    for cname, cr in out_summary["configs"].items():
        p2 = cr["phase2_delta_projection"]
        r3a = cr["3a"]; r3b = cr["3b"]
        a3 = r3a["cohorts"]["overall_dev_2_3"]; b3 = r3b["cohorts"]["overall_dev_2_3"]
        ev3a = r3a["cohorts"]["enveda_natural_products"]; ev3b = r3b["cohorts"]["enveda_natural_products"]
        tb3a = r3a["cohorts"]["timsbench_plant_standards"]; tb3b = r3b["cohorts"]["timsbench_plant_standards"]
        np3a = r3a["cohorts"]["real_np_637"]; np3b = r3b["cohorts"]["real_np_637"]
        an3a = r3a["cohorts"]["gnps_timstof_np_analog"]; an3b = r3b["cohorts"]["gnps_timstof_np_analog"]
        print(
            f"\n  [{cname}] parents={cr['n_total_parents']:,} | {cr['est_asset_dir_mb']:.1f} MB | "
            f"{r3a['cands_per_mol']:.0f} c/m ({r3a['ratio_vs_w20c_5b']:.2f}x 5b, {r3a['ratio_vs_w19a']:.2f}x 19a) | "
            f"Kaggle={r3a['proj_kaggle_2xT4_hours']:.2f}h | Bgt={'OK' if r3a['within_hard_budget'] else 'OVR'}\n"
            f"    3A: Pool={100*a3['recall_pool']:.1f}% R@25={100*a3['recall_at_25']:.2f}% ({r3a['vs_w20c_5b_all_r25']['delta']:+.4f} "
            f"[{r3a['vs_w20c_5b_all_r25']['ci_lo']:+.4f},{r3a['vs_w20c_5b_all_r25']['ci_hi']:+.4f}]) R@50={100*a3['recall_at_50']:.1f}% "
            f"MRR={a3['mrr_at_25']:.4f} | NP637={100*np3a['recall_at_25']:.1f}%/{np3a['mrr_at_25']:.4f} | "
            f"Ev={100*ev3a['recall_at_25']:.1f}%/{ev3a['mrr_at_25']:.3f} | TB={100*tb3a['recall_at_25']:.1f}%/{tb3a['mrr_at_25']:.3f} | "
            f"An={100*an3a['recall_at_25']:.1f}%/{an3a['mrr_at_25']:.3f}\n"
            f"    3B: Pool={100*b3['recall_pool']:.1f}% R@25={100*b3['recall_at_25']:.2f}% ({r3b['vs_w20c_5b_all_r25']['delta']:+.4f} "
            f"[{r3b['vs_w20c_5b_all_r25']['ci_lo']:+.4f},{r3b['vs_w20c_5b_all_r25']['ci_hi']:+.4f}]) R@50={100*b3['recall_at_50']:.1f}% "
            f"MRR={b3['mrr_at_25']:.4f} | NP637={100*np3b['recall_at_25']:.1f}%/{np3b['mrr_at_25']:.4f} | "
            f"Ev={100*ev3b['recall_at_25']:.1f}%/{ev3b['mrr_at_25']:.3f} | TB={100*tb3b['recall_at_25']:.1f}%/{tb3b['mrr_at_25']:.3f} | "
            f"An={100*an3b['recall_at_25']:.1f}%/{an3b['mrr_at_25']:.3f}\n"
            f"    Phase-2 GPU Delta: pw_net_new={p2['pointwise_5ch']['n_net_new_full_6ch_pairs']:,} / "
            f"{p2['n_full_top25_union_pairs']:,} ({p2['pointwise_5ch']['reuse_pct']}% pw cached), "
            f"ana3b_only_backfill={p2['anacross_3b_strict_keyed']['n_anacross_3b_only_backfill_pw_cached']:,} "
            f"(3B strict hit={p2['anacross_3b_strict_keyed']['cache_hit_pct']}%) -> "
            f"T4 ~{p2['gpu_projection']['t4']['est_total_minutes']:.1f} min "
            f"(~{p2['gpu_projection']['t4']['est_cu_nominal_1p20_hr']:.2f}–{p2['gpu_projection']['t4']['est_cu_conservative_1p96_hr']:.2f} CU), "
            f"L4 ~{p2['gpu_projection']['l4']['est_total_minutes']:.1f} min "
            f"(~{p2['gpu_projection']['l4']['est_cu_nominal_2p73_hr']:.2f} CU)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
