"""Step 2 (0-CU local CPU): Strict 5-fold nested OOF `alpha` tuning + Stage-1 recall CIs + CPU timing benchmark.

Evaluates `stage1_mode="h1_flare_v2"` (`alpha * z(h1_bce) + (1 - alpha) * z(flare_v2)`) vs
shipped `flare_10_6_10` (`ens4 + FLARE v2`), `h1_bce` alone, `flare_v2` alone, and `ens4` alone
on all strict `dev04` Stage-1 candidate pools (`build/track2_reach_v2/score_cache/pools/*_noref_live.parquet`,
Condition B, joined with `*_stage2_scores.parquet`).

Strict invariants:
  - 0 CU local CPU only (`OMP_NUM_THREADS=1`, `nice -n 10`).
  - ZERO CASMI reads, ZERO `fold == "external_check"` rows.
  - Strict 5-fold nested OOF over `alpha in {0.35, 0.45, 0.55, 0.65, 0.75}` selected on
    `enveda_0_4 + timsbench + np_0_4` (4 training folds -> evaluated on held-out outer fold).
  - 10,000-rep paired bootstrap 95% CIs on `R@5`, `R@10`, `R@20`, `MRR` for
    `enveda_0_4`, `timsbench`, `np_0_4`, `gnps_timstof_stress`, and `dev_0_4`.
  - Exact CPU timing (`ms/mol`, `us/cand`) and projected 400-mol Kaggle runtime delta.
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

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation.boardsim_ac_data import assert_no_casmi
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.paths import INPUTS, OUT

WORK_DIR = OUT / "w14_t09_stage1_h1_prefilter"
RES_DIR = ROOT / "pipeline" / "results" / "w14_t09_stage1_h1_prefilter"
SCORE_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
POOLS_DIR = SCORE_CACHE / "pools"

ALPHA_GRID: tuple[float, ...] = (0.35, 0.45, 0.55, 0.65, 0.75)
TUNE_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
DS_LABEL: dict[str, str] = {
    "enveda_natural_products": "enveda_0_4",
    "timsbench_plant_standards": "timsbench",
    "public_natural_products": "np_0_4",
    "gnps_timstof_stress": "gnps_timstof_stress",
}
N_BOOT = 10_000
BOOT_SEED = 20261205


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rank_metrics(ranks: np.ndarray) -> dict[str, float]:
    if len(ranks) == 0:
        return {"n": 0, "r5": 0.0, "r10": 0.0, "r20": 0.0, "mrr": 0.0, "med_rank": float("nan")}
    r = ranks.astype(np.float64)
    return {
        "n": int(len(r)),
        "r5": float(np.mean(r <= 5.0)),
        "r10": float(np.mean(r <= 10.0)),
        "r20": float(np.mean(r <= 20.0)),
        "mrr": float(np.mean(1.0 / r)),
        "med_rank": float(np.median(r)),
    }


def _paired_bootstrap_ci(
    ranks_new: np.ndarray,
    ranks_base: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """10,000-rep paired bootstrap 95% CIs for `R@5`, `R@10`, `R@20`, `MRR` (new - base)."""
    n = len(ranks_new)
    assert len(ranks_base) == n
    if n == 0:
        return {"n": 0}
    rn = ranks_new.astype(np.float64)
    rb = ranks_base.astype(np.float64)

    metrics_new = {
        "r5": (rn <= 5.0).astype(np.float64),
        "r10": (rn <= 10.0).astype(np.float64),
        "r20": (rn <= 20.0).astype(np.float64),
        "mrr": 1.0 / rn,
    }
    metrics_base = {
        "r5": (rb <= 5.0).astype(np.float64),
        "r10": (rb <= 10.0).astype(np.float64),
        "r20": (rb <= 20.0).astype(np.float64),
        "mrr": 1.0 / rb,
    }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    out: dict[str, Any] = {"n": int(n)}
    for k in ("r5", "r10", "r20", "mrr"):
        vn = metrics_new[k]
        vb = metrics_base[k]
        diff = vn - vb
        mean_n = float(vn.mean())
        mean_b = float(vb.mean())
        mean_d = float(diff.mean())
        boot_d = diff[idx].mean(axis=1)
        lo, hi = np.quantile(boot_d, [0.025, 0.975])
        p_neg = float(np.mean(boot_d <= 0.0))
        out[k] = {
            "new": round(mean_n, 4),
            "base": round(mean_b, 4),
            "delta": round(mean_d, 4),
            "ci95_lo": round(float(lo), 4),
            "ci95_hi": round(float(hi), 4),
            "p_le_0": round(p_neg, 5),
        }
    return out


def _best_rank_for_scores(
    keys: list[str],
    truth_keys: set[str],
    scores: np.ndarray,
    raw_tie: np.ndarray,
) -> int:
    """Deterministic 1-indexed best truth rank matching `score_and_select_pool_for_mol` tie-breaking."""
    order = sorted(
        range(len(keys)),
        key=lambda i: (-float(scores[i]), -float(raw_tie[i]), keys[i]),
    )
    for r0, pos in enumerate(order):
        if keys[pos] in truth_keys:
            return r0 + 1
    return len(keys) + 1


def main() -> int:
    t_all = time.time()
    h1_npz_path = WORK_DIR / "dev04_h1_logits.npz"
    if not h1_npz_path.is_file():
        raise FileNotFoundError(f"Missing {h1_npz_path}; run step1_extract_dev04_h1_logits.py first.")

    z = np.load(h1_npz_path, allow_pickle=True)
    ds_arr = [str(x) for x in z["datasets"]]
    mid_arr = [str(x) for x in z["molecule_ids"]]
    fold_arr = [str(x) for x in z["folds"]]
    h1_logits_mat = z["h1_logits"]
    has_enc_arr = z["has_enc"]

    logits_by_ds_mol: dict[tuple[str, str], np.ndarray] = {}
    fold_by_ds_mol: dict[tuple[str, str], str] = {}
    for i in range(len(mid_arr)):
        assert fold_arr[i] != "external_check", "external_check leaked into H1 logits!"
        k = (ds_arr[i], mid_arr[i])
        fold_by_ds_mol[k] = fold_arr[i]
        if bool(has_enc_arr[i]):
            logits_by_ds_mol[k] = h1_logits_mat[i]

    cdir = DC.resolve_cube_dir()
    _, mols_df, base_df, _ = DC.load_cube(cdir, channels=[])
    mols_df = mols_df[
        (mols_df["is_dev04"] == True)  # noqa: E712
        & (mols_df["fold"].astype(str) != "external_check")
    ].copy()
    assert_no_casmi(mols_df["dataset"].unique().tolist())

    # Truth keys per (dataset, molecule_id)
    ans_df = base_df[base_df["is_answer"] == True]  # noqa: E712
    truth_by_ds_mol: dict[tuple[str, str], set[str]] = {}
    for (d, m), g in ans_df.groupby(["dataset", "molecule_id"], sort=False):
        truth_by_ds_mol[(str(d), str(m))] = set(g["key"].astype(str))

    # Load all dev04 pools (Condition B, noref live) and score with DRW.score_pairs_h1_bce
    mol_records: list[dict[str, Any]] = []
    timing_by_ds: dict[str, dict[str, Any]] = {}
    fp_bits_cache: dict[str, np.ndarray | None] = {}

    # Warm up Numba JIT once on a tiny synthetic pair so per-dataset timing is post-JIT
    _warm_cache: dict[tuple[str, str], float] = {}
    DRW.score_pairs_h1_bce(
        [("warm", "CCO")],
        {"warm": np.zeros(DRW.FP5286_TOTAL_BITS, dtype=np.float32)},
        _warm_cache,
    )

    for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress"):
        assert_no_casmi([ds])
        label = DS_LABEL[ds]
        dev_mids = set(mols_df[mols_df["dataset"].astype(str) == ds]["molecule_id"].astype(str))

        s2_df = pq.read_table(SCORE_CACHE / f"{ds}_stage2_scores.parquet").to_pandas()
        s2_df = s2_df[s2_df["molecule_id"].astype(str).isin(dev_mids)]
        s2_map: dict[tuple[str, str], tuple[float, float]] = {}
        cos_cols = ["cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"]
        cos_mat = s2_df[cos_cols].to_numpy(dtype=np.float64)
        with np.errstate(all="ignore"):
            ens4_vec = np.nanmean(cos_mat, axis=1)
        fl2_vec = s2_df["flare_v2"].to_numpy(dtype=np.float64)
        for m, k, e4, fl2 in zip(s2_df["molecule_id"].astype(str), s2_df["key"].astype(str), ens4_vec, fl2_vec):
            s2_map[(m, k)] = (float(e4) if math.isfinite(e4) else float("nan"), float(fl2) if math.isfinite(fl2) else float("nan"))

        p_live = pq.read_table(POOLS_DIR / f"{ds}_noref_live.parquet").to_pandas()
        p_live = p_live[(p_live["condition"] == "B") & (p_live["molecule_id"].astype(str).isin(dev_mids))]

        pairs: list[tuple[str, str]] = []
        mol_groups: list[tuple[str, list[str], list[str], list[str]]] = []
        for mid, grp in p_live.groupby("molecule_id", sort=False):
            m_str = str(mid)
            grp_u = grp.drop_duplicates(subset=["key"], keep="first")
            keys_l = grp_u["key"].astype(str).tolist()
            smis_l = grp_u["smiles"].astype(str).tolist()
            srcs_l = grp_u["sources"].astype(str).tolist()
            if not keys_l:
                continue
            for s in smis_l:
                pairs.append((m_str, s))
            mol_groups.append((m_str, keys_l, smis_l, srcs_l))

        logits_for_ds = {
            m_str: logits_by_ds_mol.get((ds, m_str))
            for m_str, _, _, _ in mol_groups
        }
        h1_cache: dict[tuple[str, str], float] = {}
        # Use fresh per-dataset fp_bits_cache for clean uncached featurization timing
        ds_fp_cache: dict[str, np.ndarray | None] = {}
        st_h1 = DRW.score_pairs_h1_bce(pairs, logits_for_ds, h1_cache, fp_bits_cache=ds_fp_cache)
        n_mols_pool = len(mol_groups)
        n_cands_pool = len(pairs)
        timing_by_ds[label] = {
            "n_mols_with_pool": n_mols_pool,
            "total_candidates": n_cands_pool,
            "unique_smiles": st_h1["n_unique_smiles"],
            "mean_pool_size": round(n_cands_pool / max(1, n_mols_pool), 2),
            "featurize_seconds": st_h1["featurize_seconds"],
            "featurize_ms_per_unique_cand": round(1000.0 * st_h1["featurize_seconds"] / max(1, st_h1["n_unique_smiles"]), 3),
            "h1_score_seconds": st_h1["score_seconds"],
            "h1_score_ms_per_mol": round(1000.0 * st_h1["score_seconds"] / max(1, n_mols_pool), 3),
            "h1_score_us_per_cand": round(1e6 * st_h1["score_seconds"] / max(1, n_cands_pool), 2),
            "total_h1_ms_per_mol": round(1000.0 * st_h1["seconds"] / max(1, n_mols_pool), 3),
        }

        n_ans_mols = 0
        for m_str, keys_l, smis_l, srcs_l in mol_groups:
            tkeys = truth_by_ds_mol.get((ds, m_str), set())
            if not any(k in tkeys for k in keys_l):
                continue
            n_ans_mols += 1
            h_arr = np.asarray([h1_cache.get((m_str, s), float("nan")) for s in smis_l], dtype=np.float64)
            e_arr = np.asarray([s2_map.get((m_str, k), (float("nan"), float("nan")))[0] for k in keys_l], dtype=np.float64)
            f_arr = np.asarray([s2_map.get((m_str, k), (float("nan"), float("nan")))[1] for k in keys_l], dtype=np.float64)
            hz = DRW._safe_zscore(h_arr)
            ez = DRW._safe_zscore(e_arr)
            fz = DRW._safe_zscore(f_arr)
            use_h1 = bool(np.isfinite(h_arr).any())
            use_fl = bool(np.isfinite(f_arr).any())
            use_e4 = bool(np.isfinite(e_arr).any())

            # Compute ranks for all methods
            ranks: dict[str, int] = {}
            # Baseline: shipped flare_10_6_10 weights (0.55 * z(flare_v2) + 0.45 * z(ens4))
            sc_base = np.where(
                np.isfinite(f_arr) & np.isfinite(e_arr),
                0.55 * fz + 0.45 * ez,
                np.where(np.isfinite(f_arr), fz, np.where(np.isfinite(e_arr), ez, 0.0)),
            )
            tie_base = np.where(np.isfinite(f_arr), f_arr, np.where(np.isfinite(e_arr), e_arr, -1e9))
            ranks["flare_10_6_10"] = _best_rank_for_scores(keys_l, tkeys, sc_base, tie_base)

            # Equal 50/50 ens4 + flare_v2 (probe parity)
            sc_eq = 0.5 * fz + 0.5 * ez
            ranks["ens4_plus_flare_v2_50_50"] = _best_rank_for_scores(keys_l, tkeys, sc_eq, tie_base)

            # Single signals
            ranks["flare_v2_only"] = _best_rank_for_scores(
                keys_l, tkeys, np.where(np.isfinite(f_arr), fz, -1e9), np.where(np.isfinite(f_arr), f_arr, -1e9)
            )
            ranks["ens4_only"] = _best_rank_for_scores(
                keys_l, tkeys, np.where(np.isfinite(e_arr), ez, -1e9), np.where(np.isfinite(e_arr), e_arr, -1e9)
            )
            ranks["h1_bce_only"] = _best_rank_for_scores(
                keys_l, tkeys, np.where(np.isfinite(h_arr), hz, -1e9), np.where(np.isfinite(h_arr), h_arr, -1e9)
            )

            # Alpha grid for h1_flare_v2 (matches score_and_select_pool_for_mol exactly)
            tie_h1 = np.where(np.isfinite(h_arr), h_arr, np.where(np.isfinite(f_arr), f_arr, -1e9))
            for a in ALPHA_GRID:
                sc_a = np.where(
                    np.isfinite(h_arr) & np.isfinite(f_arr),
                    a * hz + (1.0 - a) * fz,
                    np.where(np.isfinite(h_arr), hz, np.where(np.isfinite(f_arr), fz, 0.0)),
                )
                ranks[f"h1_flare_v2_a{int(round(a*100)):02d}"] = _best_rank_for_scores(keys_l, tkeys, sc_a, tie_h1)

            mol_records.append({
                "dataset": ds,
                "label": label,
                "molecule_id": m_str,
                "fold": fold_by_ds_mol[(ds, m_str)],
                "pool_size": len(keys_l),
                "has_h1": use_h1,
                "has_fl2": use_fl,
                "has_ens4": use_e4,
                "ranks": ranks,
            })

        _log(
            f"[{label}] pools={n_mols_pool} (ans_in_pool={n_ans_mols}, cands={n_cands_pool}) | "
            f"H1 score={timing_by_ds[label]['h1_score_ms_per_mol']:.3f} ms/mol "
            f"({timing_by_ds[label]['h1_score_us_per_cand']:.1f} us/cand), "
            f"feat={timing_by_ds[label]['featurize_ms_per_unique_cand']:.3f} ms/uniq-cand"
        )

    # Strict 5-fold nested OOF alpha selection on enveda_0_4 + timsbench + np_0_4
    # Selection objective on inner 4 folds: equal-weight macro-average of (R@5, R@10, R@20, MRR)
    # across the 3 NP tuning datasets (enveda_0_4, timsbench, np_0_4).
    fold_selected_alpha: dict[str, float] = {}
    fold_inner_scores: dict[str, dict[str, float]] = {}

    for outer_f in ("0", "1", "2", "3", "4"):
        best_a = ALPHA_GRID[0]
        best_obj = -1e9
        inner_table: dict[str, float] = {}
        for a in ALPHA_GRID:
            ak = f"h1_flare_v2_a{int(round(a*100)):02d}"
            ds_objs = []
            for tds in TUNE_DATASETS:
                rs = np.asarray(
                    [r["ranks"][ak] for r in mol_records if r["dataset"] == tds and r["fold"] != outer_f],
                    dtype=np.int64,
                )
                if len(rs) > 0:
                    m = _rank_metrics(rs)
                    ds_objs.append(0.25 * (m["r5"] + m["r10"] + m["r20"] + m["mrr"]))
            obj = float(np.mean(ds_objs)) if ds_objs else 0.0
            inner_table[f"{a:.2f}"] = round(obj, 5)
            if obj > best_obj + 1e-12:
                best_obj = obj
                best_a = a
        fold_selected_alpha[outer_f] = best_a
        fold_inner_scores[outer_f] = inner_table
        _log(f"Nested OOF outer fold {outer_f}: selected alpha={best_a:.2f} (inner obj={best_obj:.5f})")

    # Majority/modal (or mean-rounded-to-grid) locked alpha across the 5 folds
    alpha_counts = {a: sum(1 for v in fold_selected_alpha.values() if abs(v - a) < 1e-9) for a in ALPHA_GRID}
    # Tie-break by full-dev04 inner objective across TUNE_DATASETS
    full_objs = {}
    for a in ALPHA_GRID:
        ak = f"h1_flare_v2_a{int(round(a*100)):02d}"
        ds_objs = []
        for tds in TUNE_DATASETS:
            rs = np.asarray([r["ranks"][ak] for r in mol_records if r["dataset"] == tds], dtype=np.int64)
            m = _rank_metrics(rs)
            ds_objs.append(0.25 * (m["r5"] + m["r10"] + m["r20"] + m["mrr"]))
        full_objs[a] = float(np.mean(ds_objs))
    locked_alpha = sorted(ALPHA_GRID, key=lambda a: (-alpha_counts[a], -full_objs[a], a))[0]
    locked_key = f"h1_flare_v2_a{int(round(locked_alpha*100)):02d}"
    _log(f"LOCKED alpha = {locked_alpha:.2f} (fold votes={alpha_counts}, full_objs={ {f'{k:.2f}': round(v, 5) for k, v in full_objs.items()} })")

    # Attach nested OOF rank to each molecule
    for r in mol_records:
        a_f = fold_selected_alpha[r["fold"]]
        r["ranks"]["h1_flare_v2_nested_oof"] = r["ranks"][f"h1_flare_v2_a{int(round(a_f*100)):02d}"]

    # Summarize per dataset + pooled dev_0_4
    subsets = [
        ("enveda_0_4", [r for r in mol_records if r["label"] == "enveda_0_4"]),
        ("timsbench", [r for r in mol_records if r["label"] == "timsbench"]),
        ("np_0_4", [r for r in mol_records if r["label"] == "np_0_4"]),
        ("gnps_timstof_stress", [r for r in mol_records if r["label"] == "gnps_timstof_stress"]),
        ("dev_0_4", mol_records),
    ]

    all_methods = (
        ["flare_10_6_10", "ens4_plus_flare_v2_50_50", "flare_v2_only", "ens4_only", "h1_bce_only"]
        + [f"h1_flare_v2_a{int(round(a*100)):02d}" for a in ALPHA_GRID]
        + ["h1_flare_v2_nested_oof"]
    )
    metrics_by_subset: dict[str, dict[str, Any]] = {}
    paired_ci_nested_vs_base: dict[str, dict[str, Any]] = {}
    paired_ci_locked_vs_base: dict[str, dict[str, Any]] = {}

    for sname, recs in subsets:
        m_sub: dict[str, Any] = {}
        for mname in all_methods:
            rs = np.asarray([r["ranks"][mname] for r in recs], dtype=np.int64)
            m_sub[mname] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in _rank_metrics(rs).items()}
        metrics_by_subset[sname] = m_sub

        rs_base = np.asarray([r["ranks"]["flare_10_6_10"] for r in recs], dtype=np.int64)
        rs_oof = np.asarray([r["ranks"]["h1_flare_v2_nested_oof"] for r in recs], dtype=np.int64)
        rs_lock = np.asarray([r["ranks"][locked_key] for r in recs], dtype=np.int64)
        paired_ci_nested_vs_base[sname] = _paired_bootstrap_ci(rs_oof, rs_base, n_boot=N_BOOT, seed=BOOT_SEED)
        paired_ci_locked_vs_base[sname] = _paired_bootstrap_ci(rs_lock, rs_base, n_boot=N_BOOT, seed=BOOT_SEED + 1)

        ci = paired_ci_nested_vs_base[sname]
        _log(
            f"  [{sname} n={ci['n']}] nested-OOF vs flare_10_6_10: "
            f"R@5 {ci['r5']['base']:.4f}->{ci['r5']['new']:.4f} ({ci['r5']['delta']:+.4f} [{ci['r5']['ci95_lo']:+.4f},{ci['r5']['ci95_hi']:+.4f}]) | "
            f"R@10 {ci['r10']['base']:.4f}->{ci['r10']['new']:.4f} ({ci['r10']['delta']:+.4f} [{ci['r10']['ci95_lo']:+.4f},{ci['r10']['ci95_hi']:+.4f}]) | "
            f"R@20 {ci['r20']['base']:.4f}->{ci['r20']['new']:.4f} ({ci['r20']['delta']:+.4f}) | "
            f"MRR {ci['mrr']['base']:.4f}->{ci['mrr']['new']:.4f} ({ci['mrr']['delta']:+.4f})"
        )

    # Projected Kaggle 2x T4 / CPU wall-clock delta for 400 molecules
    # Mean across real timsTOF NP datasets (enveda_0_4 + timsbench)
    env_t = timing_by_ds["enveda_0_4"]
    tb_t = timing_by_ds["timsbench"]
    tot_m_np = env_t["n_mols_with_pool"] + tb_t["n_mols_with_pool"]
    tot_feat_s = env_t["featurize_seconds"] + tb_t["featurize_seconds"]
    tot_score_s = env_t["h1_score_seconds"] + tb_t["h1_score_seconds"]
    ms_per_mol_feat = 1000.0 * tot_feat_s / max(1, tot_m_np)
    ms_per_mol_score = 1000.0 * tot_score_s / max(1, tot_m_np)
    ms_per_mol_total = ms_per_mol_feat + ms_per_mol_score
    proj_400_sec = 400.0 * ms_per_mol_total / 1000.0
    # Note: this is an upper bound (single-core featurization, no cross-mol cache) and ignores
    # the savings from eliminating the Stage-1 ens4 neural ranker pass (~25-40s saved per 400 mols).

    out = {
        "alpha_grid": list(ALPHA_GRID),
        "tune_datasets": [DS_LABEL[d] for d in TUNE_DATASETS],
        "fold_selected_alpha": fold_selected_alpha,
        "fold_inner_scores": fold_inner_scores,
        "locked_alpha": locked_alpha,
        "full_tune_objectives": {f"{k:.2f}": round(v, 5) for k, v in full_objs.items()},
        "n_bootstrap": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "casmi_files_read": 0,
        "external_check_rows": 0,
        "metrics_by_subset": metrics_by_subset,
        "paired_ci_nested_oof_vs_flare_10_6_10": paired_ci_nested_vs_base,
        "paired_ci_locked_alpha_vs_flare_10_6_10": paired_ci_locked_vs_base,
        "cpu_timing_by_dataset": timing_by_ds,
        "projected_kaggle_400mol": {
            "ms_per_mol_featurize_single_core": round(ms_per_mol_feat, 3),
            "ms_per_mol_csr_dot": round(ms_per_mol_score, 3),
            "ms_per_mol_total_h1_cpu": round(ms_per_mol_total, 3),
            "projected_400mol_h1_cpu_seconds": round(proj_400_sec, 2),
            "projected_400mol_h1_cpu_minutes": round(proj_400_sec / 60.0, 4),
            "note": "Upper bound (1 CPU core, uncached RDKit FP5286); net delta vs flare_10_6_10 is negative because Stage-1 ens4 neural scoring is removed and W13-C1 mean_fp_logits are reused with 0 extra spectrum forward passes.",
        },
        "elapsed_seconds": round(time.time() - t_all, 2),
    }
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RES_DIR / "stage1_nested_oof_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path} in {out['elapsed_seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
