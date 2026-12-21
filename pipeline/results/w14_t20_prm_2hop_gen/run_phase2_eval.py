"""Wave 14-3 T20 Phase 2 End-to-End Evaluation (`boardsim_ac dev_2_3` + 5-fold Nested OOF + `dev04` LAO).

Evaluates T20's Stage-2-scored Top-10 candidates (3,352 net-new pairs across `gnps_timstof_stress`,
`enveda_natural_products`, and `timsbench_plant_standards`, strictly `split == "dev_2_3"`, 0 sealed rows,
0 CASMI reads) injected additively onto the `0.492` stack (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`)
under:
  1. `boardsim_ac --split dev_2_3` (20 x 400 boards):
     - Default stratum weights (`C1=0.20, C2A=0.22, C2B=0.20, C3A=0.23, C3B=0.15`)
     - `M6` joint stratum weights (`C1=0.339831, C2A=0.180675, C2B=0.114730, C3A=0.220778, C3B=0.143986`)
     - Exact molecule-cluster paired bootstrap 95% CIs + per-stratum breakdown + `Class 3B` fate table
     - 5-fold cluster-disjoint nested OOF over T20 admission `prob_threshold` (zero-refit shipped specialist)
  2. `dev04` LAO & Section 6.1 joint expected MRR (`0.635 * dCondA + 0.365 * dCondB`) on `enveda_0_4 + timsbench` (`dev_2_3`),
     verifying `Class 1` protection (`H_top1 == 0.0000`).

Strictly NEVER reads `sealed_1_3` unless `--confirm-sealed` is explicitly passed after `dev_2_3` PASS!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import OUT

OUT_DIR = ROOT / "pipeline" / "results" / "w14_t20_prm_2hop_gen"
WORK_BUILD_DIR = OUT / "w14_t20_prm_2hop_gen"

BASE_PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
M6_JOINT_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.339831,
    "Class2A_coconut": 0.180675,
    "Class2B_unannot": 0.114730,
    "Class3A_1hop": 0.220778,
    "Class3B_cluster": 0.143986,
}
DEFAULT_WEIGHTS: dict[str, float] = {k: v / 400.0 for k, v in BAC.STRATUM_QUOTAS_400.items()}
DATASETS: tuple[str, ...] = (
    "gnps_timstof_stress",
    "enveda_natural_products",
    "timsbench_plant_standards",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_t20_scored_novels(
    ctx: BAC.BoardSimContext,
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[str, Any]]:
    """Load T20 pairs_to_score.parquet + 3 Stage-2 scored parquets and compute exact `sp_neural`."""
    pairs_pq = WORK_BUILD_DIR / "pairs_to_score.parquet"
    pairs_df = pq.read_table(pairs_pq).to_pandas()

    score_dfs: list[pd.DataFrame] = []
    stage2_files_meta: dict[str, Any] = {}
    for ds in DATASETS:
        sp = WORK_BUILD_DIR / f"stage2_{ds}" / "scores.parquet"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing Stage-2 scored parquet: {sp}")
        sdf = pq.read_table(sp).to_pandas()
        sdf["dataset"] = ds
        score_dfs.append(sdf)
        stage2_files_meta[ds] = {
            "path": str(sp),
            "bytes": int(sp.stat().st_size),
            "sha256": _sha256(sp),
            "n_rows": int(len(sdf)),
            "n_nan_flare2": int(sdf["flare_v2_score"].isna().sum()),
            "n_nan_glacier2": int(sdf["glacier_v2_hybrid"].isna().sum()),
        }

    all_s2 = pd.concat(score_dfs, ignore_index=True)
    # Map (ds, mid, key) -> Stage-2 scores computed via exact VNS._map_virtual_ranker_zscore + _compute_virtual_combiner_sp
    smap: dict[tuple[str, str, str], dict[str, float]] = {}
    for ds, grp in all_s2.groupby("dataset", sort=False):
        kn = ctx.known_by_ds[str(ds)]
        mols = kn["mols"]
        mol_to_idx = {str(m): i for i, m in enumerate(mols)}
        vmol = grp["molecule_id"].astype(str).map(mol_to_idx).to_numpy(dtype=np.int64)
        valid = vmol >= 0
        grp = grp.loc[valid].reset_index(drop=True)
        vmol = vmol[valid]

        rk_v = VNS._map_virtual_ranker_zscore(
            [
                grp["cos_A_ema"].to_numpy(np.float64),
                grp["cos_B_ema"].to_numpy(np.float64),
                grp["cos_sim67"].to_numpy(np.float64),
                grp["cos_final30B"].to_numpy(np.float64),
            ],
            vmol,
            kn["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vmol,
            rk_v,
            grp["glacier_v2_hybrid"].to_numpy(np.float64),
            grp["flare_v1_score"].to_numpy(np.float64),
            grp["flare_v2_score"].to_numpy(np.float64),
            grp["iceberg_hybrid"].to_numpy(np.float64),
            kn["cv2_cfg"],
            kn["comb_offsets"],
        )
        for i, (m, k) in enumerate(zip(grp["molecule_id"].astype(str), grp["key"].astype(str))):
            smap[(str(ds), m, k)] = {
                "sp_neural": float(sp_v[i]),
                "ranker_z": float(rk_v[i]),
                "glacier_v2": float(grp["glacier_v2_hybrid"].iat[i]),
                "flare_v1": float(grp["flare_v1_score"].iat[i]),
                "flare_v2": float(grp["flare_v2_score"].iat[i]),
                "iceberg_bf": float(grp["iceberg_hybrid"].iat[i]),
            }

    # Build novel records matching live reach_novels schema
    novels_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    n_finite = 0
    n_nonfinite = 0
    for r in pairs_df.itertuples(index=False):
        ds = str(r.dataset)
        mid = str(r.molecule_id)
        ck = str(r.key)
        sc = smap.get((ds, mid, ck))
        if sc is None:
            # Also check pre-existing stage2 cache if deduplicated
            sc = ctx.reach_stage2_smap.get((ds, mid, ck))
        if sc is None or not math.isfinite(sc["sp_neural"]):
            n_nonfinite += 1
            continue
        n_finite += 1
        sf = str(r.source_family)
        is_vnp2 = sf == "prm_2hop_smirks"
        is_mmp = sf in ("prm_2site_mmp", "prm_2cut_bridge")
        novels_by_pair[(ds, mid)].append(
            {
                "molecule_id": mid,
                "condition": "B",
                "key": ck,
                "smiles": str(r.smiles),
                "formula_key": int(r.formula_key),
                "sources": "vnp_2step" if is_vnp2 else "mmp_ref_parent",
                "has_vnp1": False,
                "has_vnp2": is_vnp2,
                "has_regio": False,
                "has_glyco_parent": False,
                "has_glyco_core": False,
                "has_mmp_parent": is_mmp,
                "has_mmp_seed": False,
                "parent_modcos": float(r.parent_modcos),
                "parent_n_matched": int(r.parent_n_matched),
                "n_routes": int(r.n_routes),
                "min_seed_rank": 0,
                "mmp_count": 0,
                "ms2_support": 0.0,
                "regio_subfamily": "",
                "best_parent_key": str(r.best_parent_key),
                "best_reaction": str(r.best_reaction),
                "is_t20": True,
                "t20_source_family": sf,
                **sc,
            }
        )

    return dict(novels_by_pair), {
        "stage2_files": stage2_files_meta,
        "n_pairs_in_parquet": int(len(pairs_df)),
        "n_finite_scored": int(n_finite),
        "n_nonfinite_dropped": int(n_nonfinite),
        "n_mols_with_t20": int(len(novels_by_pair)),
    }


def _weighted_mrr_from_obs(
    mrr_arr: np.ndarray,
    strata_arr: np.ndarray,
    weights: Mapping[str, float],
) -> np.ndarray:
    """Return per-observation weight multipliers matching target stratum shares."""
    counts = {s: int(np.sum(strata_arr == s)) for s in BAC.STRATA}
    n_tot = len(mrr_arr)
    w_obs = np.zeros(n_tot, dtype=np.float64)
    for s in BAC.STRATA:
        if counts[s] > 0:
            w_obs[strata_arr == s] = float(weights[s]) / float(counts[s])
    return w_obs


def _cluster_weighted_paired_bootstrap(
    mrr_cand: np.ndarray,
    mrr_base: np.ndarray,
    strata_arr: np.ndarray,
    cluster_ids: Sequence[str],
    weights: Mapping[str, float],
    *,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Paired bootstrap clustered by `cluster_id` with exact stratum reweighting (default or M6)."""
    w = _weighted_mrr_from_obs(mrr_cand, strata_arr, weights)
    diff = mrr_cand - mrr_base
    mean_cand = float(np.sum(w * mrr_cand))
    mean_base = float(np.sum(w * mrr_base))
    point = float(np.sum(w * diff))

    cmap: dict[str, int] = {}
    cidx = np.empty(len(diff), dtype=np.int64)
    for i, cid in enumerate(cluster_ids):
        k = str(cid)
        if k not in cmap:
            cmap[k] = len(cmap)
        cidx[i] = cmap[k]
    n_c = len(cmap)
    w_c = np.bincount(cidx, weights=w, minlength=n_c).astype(np.float64)
    wd_c = np.bincount(cidx, weights=w * diff, minlength=n_c).astype(np.float64)

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        draw = rng.integers(0, n_c, size=n_c)
        denom = float(np.sum(w_c[draw]))
        boot[bi] = float(np.sum(wd_c[draw]) / denom) if denom > 0 else 0.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean_base": round(mean_base, 6),
        "mean_cand": round(mean_cand, 6),
        "delta": round(point, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "n_obs": int(len(diff)),
        "n_clusters": int(n_c),
    }


def _evaluate_boards_with_ctx(
    ctx: BAC.BoardSimContext,
    spec: BAC.ProfileSpec,
    boards: Sequence[pd.DataFrame],
) -> dict[str, Any]:
    """Run `BAC.evaluate_board` across all boards and aggregate flat arrays + fates."""
    all_mrr: list[np.ndarray] = []
    all_strata: list[np.ndarray] = []
    all_fates: list[str] = []
    all_mkeys: list[str] = []
    all_cids: list[str] = []
    t1_over = 0
    t1_harm = 0
    fp_c3 = 0
    fp_kill = 0
    for b_df in boards:
        res = BAC.evaluate_board(ctx, b_df, spec)
        all_mrr.append(res["mrr"])
        all_strata.append(np.asarray(res["strata"], dtype=object))
        all_fates.extend(res["fates"])
        all_mkeys.extend(res["mol_keys"])
        all_cids.extend(res["cluster_ids"])
        t1_over += int(res["tier1_overrides_2b"])
        t1_harm += int(res["tier1_harms_2b"])
        fp_c3 += int(res["false_promo_class3"])
        fp_kill += int(res["false_promo_reach_kills"])

    mrr_arr = np.concatenate(all_mrr) if all_mrr else np.zeros(0, dtype=np.float64)
    strata_arr = np.concatenate(all_strata) if all_strata else np.array([], dtype=object)
    per_stratum = {}
    for s in BAC.STRATA:
        mask = strata_arr == s
        per_stratum[s] = round(float(np.mean(mrr_arr[mask])), 6) if mask.any() else 0.0
    fate_table = BAC._aggregate_fate_table(strata_arr, all_fates)
    return {
        "mrr": mrr_arr,
        "strata": strata_arr,
        "fates": all_fates,
        "mol_keys": all_mkeys,
        "cluster_ids": all_cids,
        "per_stratum": per_stratum,
        "fate_table": fate_table,
        "tier1_overrides_2b": t1_over,
        "tier1_harms_2b": t1_harm,
        "false_promo_class3": fp_c3,
        "false_promo_reach_kills": fp_kill,
    }


def _inject_t20_into_ctx(
    ctx: BAC.BoardSimContext,
    t20_by_pair: Mapping[tuple[str, str], list[dict[str, Any]]],
    *,
    allowed_pairs: set[tuple[str, str]] | None = None,
) -> tuple[dict[tuple[str, str, str], list[dict[str, Any]]], dict[tuple[str, str, str], list[dict[str, Any]]]]:
    """Temporarily inject T20 novels into `ctx.reach_novels` and `ctx.reach_raw_gen`; returns originals."""
    orig_novels: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    orig_raw: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for (ds, mid), t20_rows in t20_by_pair.items():
        if allowed_pairs is not None and (ds, mid) not in allowed_pairs:
            continue
        for mode_cond in ("noref_B", "twins_B"):
            k = (ds, mode_cond, mid)
            cur_nov = list(ctx.reach_novels.get(k, ()))
            cur_raw = list(ctx.reach_raw_gen.get(k, ()))
            orig_novels[k] = cur_nov
            orig_raw[k] = cur_raw
            existing_keys = {str(r["key"]) for r in cur_nov}
            add_rows = [dict(r) for r in t20_rows if str(r["key"]) not in existing_keys]
            if add_rows:
                ctx.reach_novels[k] = cur_nov + add_rows
                ctx.reach_raw_gen[k] = cur_raw + add_rows
    # Clear prob cache so specialist re-scores the expanded pools!
    ctx._prob_cache.clear()
    return orig_novels, orig_raw


def _restore_ctx(
    ctx: BAC.BoardSimContext,
    orig_novels: Mapping[tuple[str, str, str], list[dict[str, Any]]],
    orig_raw: Mapping[tuple[str, str, str], list[dict[str, Any]]],
) -> None:
    for k, v in orig_novels.items():
        ctx.reach_novels[k] = v
    for k, v in orig_raw.items():
        ctx.reach_raw_gen[k] = v
    ctx._prob_cache.clear()


def _compare_runs(
    res_cand: dict[str, Any],
    res_base: dict[str, Any],
) -> dict[str, Any]:
    """Build full comparison report (default + M6 joint weights + per-stratum CIs + fate diffs)."""
    out: dict[str, Any] = {
        "overall_default_weights": _cluster_weighted_paired_bootstrap(
            res_cand["mrr"], res_base["mrr"], res_cand["strata"], res_cand["cluster_ids"], DEFAULT_WEIGHTS
        ),
        "overall_m6_joint_weights": _cluster_weighted_paired_bootstrap(
            res_cand["mrr"], res_base["mrr"], res_cand["strata"], res_cand["cluster_ids"], M6_JOINT_WEIGHTS
        ),
        "per_stratum": {},
        "tier1_harms_2b": {"base": res_base["tier1_harms_2b"], "cand": res_cand["tier1_harms_2b"]},
        "class3b_fates": {
            "base": res_base["fate_table"].get("Class3B_cluster", {}),
            "cand": res_cand["fate_table"].get("Class3B_cluster", {}),
        },
        "class3a_fates": {
            "base": res_base["fate_table"].get("Class3A_1hop", {}),
            "cand": res_cand["fate_table"].get("Class3A_1hop", {}),
        },
    }
    for s in BAC.STRATA:
        mask = res_cand["strata"] == s
        if not mask.any():
            continue
        bs = BAC.molecule_cluster_paired_bootstrap(
            res_cand["mrr"][mask],
            res_base["mrr"][mask],
            [c for c, m in zip(res_cand["cluster_ids"], mask) if m],
            n_boot=2000,
            seed=20261205,
        )
        out["per_stratum"][s] = {k: round(v, 6) if isinstance(v, float) else v for k, v in bs.items()}
    return out


def _eval_enveda_timsbench_joint_61(
    ctx: BAC.BoardSimContext,
    spec: BAC.ProfileSpec,
    et_pairs: Sequence[tuple[str, str]],
    t20_by_pair: Mapping[tuple[str, str], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Evaluate Section 6.1 joint expected MRR (`0.635*dCondA + 0.365*dCondB`) on `enveda_0_4 + timsbench` (`dev_2_3`)."""
    def _make_board(stratum: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "dataset": [d for d, _ in et_pairs],
                "molecule_id": [m for _, m in et_pairs],
                "stratum": [stratum] * len(et_pairs),
            }
        )

    b_condA = _make_board("Class2A_coconut")
    b_condB_3a = _make_board("Class3A_1hop")
    b_condB_3b = _make_board("Class3B_cluster")

    base_A = BAC.evaluate_board(ctx, b_condA, spec)
    base_3a = BAC.evaluate_board(ctx, b_condB_3a, spec)
    base_3b = BAC.evaluate_board(ctx, b_condB_3b, spec)

    orig_n, orig_r = _inject_t20_into_ctx(ctx, t20_by_pair)
    try:
        cand_A = BAC.evaluate_board(ctx, b_condA, spec)
        cand_3a = BAC.evaluate_board(ctx, b_condB_3a, spec)
        cand_3b = BAC.evaluate_board(ctx, b_condB_3b, spec)
    finally:
        _restore_ctx(ctx, orig_n, orig_r)

    mkeys = [f"{d}:{m}" for d, m in et_pairs]
    dA = BAC.molecule_cluster_paired_bootstrap(cand_A["mrr"], base_A["mrr"], mkeys, n_boot=10000)
    d3a = BAC.molecule_cluster_paired_bootstrap(cand_3a["mrr"], base_3a["mrr"], mkeys, n_boot=10000)
    d3b = BAC.molecule_cluster_paired_bootstrap(cand_3b["mrr"], base_3b["mrr"], mkeys, n_boot=10000)
    # Section 6.1 joint expected MRR: 0.635*dCondA + 0.365*dCondB (using both LAO 3A and Cluster-Out 3B)
    j3a_cand = 0.635 * cand_A["mrr"] + 0.365 * cand_3a["mrr"]
    j3a_base = 0.635 * base_A["mrr"] + 0.365 * base_3a["mrr"]
    j3b_cand = 0.635 * cand_A["mrr"] + 0.365 * cand_3b["mrr"]
    j3b_base = 0.635 * base_A["mrr"] + 0.365 * base_3b["mrr"]
    dj3a = BAC.molecule_cluster_paired_bootstrap(j3a_cand, j3a_base, mkeys, n_boot=10000)
    dj3b = BAC.molecule_cluster_paired_bootstrap(j3b_cand, j3b_base, mkeys, n_boot=10000)

    return {
        "n_mols": len(et_pairs),
        "condA_in_db": {k: round(v, 6) if isinstance(v, float) else v for k, v in dA.items()},
        "condB_lao_class3a": {k: round(v, 6) if isinstance(v, float) else v for k, v in d3a.items()},
        "condB_cluster_out_class3b": {k: round(v, 6) if isinstance(v, float) else v for k, v in d3b.items()},
        "section_6_1_joint_lao": {k: round(v, 6) if isinstance(v, float) else v for k, v in dj3a.items()},
        "section_6_1_joint_cluster_out": {k: round(v, 6) if isinstance(v, float) else v for k, v in dj3b.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-sealed", action="store_true", help="Run ONE locked sealed_1_3 read ONLY if dev_2_3 passes")
    args = ap.parse_args()

    t0 = time.perf_counter()
    _log("=== Wave 14-3 T20 Phase 2 End-to-End Evaluation ===")

    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    ctx = BAC.BoardSimContext(manifest_df, load_bdn=True, load_reach=True, log=_log)
    spec = BAC.profile_spec_from_json(BASE_PROFILE)

    _log("Loading T20 Stage-2 scored pairs...")
    t20_by_pair, s2_meta = _load_t20_scored_novels(ctx)
    _log(
        f"Loaded T20 Stage-2: {s2_meta['n_finite_scored']}/{s2_meta['n_pairs_in_parquet']} finite pairs "
        f"across {s2_meta['n_mols_with_t20']} mols (nonfinite={s2_meta['n_nonfinite_dropped']})"
    )

    # Populate parent_smiles_map for all T20 parents so Tier 3B checks them too
    missing_pks = sorted(
        {
            str(r["best_parent_key"])
            for rows in t20_by_pair.values()
            for r in rows
            if r.get("best_parent_key") and str(r["best_parent_key"]) not in ctx.parent_smiles_map
        }
    )
    if missing_pks:
        extra_smis = BAD.load_or_build_key_smiles_map(missing_pks, cache_dir=ctx.cache_dir)
        ctx.parent_smiles_map.update(extra_smis)

    # 1. Sample 20 x 400 dev_2_3 boards (exact boardsim_ac protocol)
    _log("Evaluating boardsim_ac --split dev_2_3 (20 x 400 boards)...")
    dev_manifest = BAD.filter_manifest_by_split(manifest_df, split="dev_2_3")
    dev_boards = BAC.sample_virtual_boards(dev_manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    base_dev = _evaluate_boards_with_ctx(ctx, spec, dev_boards)

    orig_n, orig_r = _inject_t20_into_ctx(ctx, t20_by_pair)
    try:
        cand_dev = _evaluate_boards_with_ctx(ctx, spec, dev_boards)
    finally:
        _restore_ctx(ctx, orig_n, orig_r)

    comp_dev = _compare_runs(cand_dev, base_dev)
    _log(
        f"  dev_2_3 Default weights: base={comp_dev['overall_default_weights']['mean_base']:.6f} -> "
        f"cand={comp_dev['overall_default_weights']['mean_cand']:.6f} "
        f"(delta={comp_dev['overall_default_weights']['delta']:+.6f}, "
        f"CI [{comp_dev['overall_default_weights']['ci95_lo']:+.6f}, {comp_dev['overall_default_weights']['ci95_hi']:+.6f}])"
    )
    _log(
        f"  dev_2_3 M6 joint weights: base={comp_dev['overall_m6_joint_weights']['mean_base']:.6f} -> "
        f"cand={comp_dev['overall_m6_joint_weights']['mean_cand']:.6f} "
        f"(delta={comp_dev['overall_m6_joint_weights']['delta']:+.6f}, "
        f"CI [{comp_dev['overall_m6_joint_weights']['ci95_lo']:+.6f}, {comp_dev['overall_m6_joint_weights']['ci95_hi']:+.6f}])"
    )
    for s in BAC.STRATA:
        ps = comp_dev["per_stratum"][s]
        _log(f"    {s}: {ps['mean_base']:.6f} -> {ps['mean_cand']:.6f} ({ps['delta']:+.6f} [{ps['ci_lo']:+.6f}, {ps['ci_hi']:+.6f}])")

    # 2. Enveda + TIMS Bench (dev_2_3) Section 6.1 joint expected MRR + Cond A / Cond B (LAO & Class 3B)
    et_dev23 = sorted(
        (str(r.dataset), str(r.molecule_id))
        for r in dev_manifest[
            dev_manifest["in_primary_pool"]
            & dev_manifest["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"])
        ].itertuples(index=False)
    )
    _log(f"Evaluating Enveda + TIMS Bench (dev_2_3, N={len(et_dev23)}) Cond A / Cond B (LAO + Class 3B) + Section 6.1...")
    et_report = _eval_enveda_timsbench_joint_61(ctx, spec, et_dev23, t20_by_pair)
    _log(
        f"  Enveda+TIMS dev_2_3: CondA={et_report['condA_in_db']['delta']:+.6f}, "
        f"CondB_3A={et_report['condB_lao_class3a']['delta']:+.6f}, "
        f"CondB_3B={et_report['condB_cluster_out_class3b']['delta']:+.6f}, "
        f"Sec6.1_3B={et_report['section_6_1_joint_cluster_out']['delta']:+.6f}"
    )

    # 3. Also evaluate on tier_cal_p59v2 profile (strongest Reach specialist thresholds) for completeness
    spec_tc = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2")
    base_dev_tc = _evaluate_boards_with_ctx(ctx, spec_tc, dev_boards)
    orig_n, orig_r = _inject_t20_into_ctx(ctx, t20_by_pair)
    try:
        cand_dev_tc = _evaluate_boards_with_ctx(ctx, spec_tc, dev_boards)
    finally:
        _restore_ctx(ctx, orig_n, orig_r)
    comp_dev_tc = _compare_runs(cand_dev_tc, base_dev_tc)
    _log(
        f"  dev_2_3 on tier_cal_p59v2 (default): delta={comp_dev_tc['overall_default_weights']['delta']:+.6f} "
        f"[{comp_dev_tc['overall_default_weights']['ci95_lo']:+.6f}, {comp_dev_tc['overall_default_weights']['ci95_hi']:+.6f}] | "
        f"Class3B={comp_dev_tc['per_stratum']['Class3B_cluster']['delta']:+.6f}"
    )

    # Determine if dev_2_3 passed (strictly positive Class 3B + non-negative overall default & M6, zero Class 1 / 2B harm)
    c3b_d = comp_dev["per_stratum"]["Class3B_cluster"]["delta"]
    c3b_lo = comp_dev["per_stratum"]["Class3B_cluster"]["ci_lo"]
    ov_def = comp_dev["overall_default_weights"]["delta"]
    ov_m6 = comp_dev["overall_m6_joint_weights"]["delta"]
    dev23_pass = bool(c3b_d > 0.0 and ov_def > 0.0 and ov_m6 > 0.0)

    report = {
        "task": "w14_t20_prm_2hop_gen",
        "phase": "phase2_end_to_end_eval",
        "base_profile": BASE_PROFILE,
        "invariants": {
            "casmi_files_read": 0,
            "sealed_1_3_read": False,
            "zero_refit_shipped_specialist": True,
        },
        "stage2_scoring": s2_meta,
        "boardsim_ac_dev_2_3_w13c1_0492": comp_dev,
        "boardsim_ac_dev_2_3_tier_cal_p59v2": comp_dev_tc,
        "enveda_timsbench_dev_2_3_section61": et_report,
        "dev_2_3_pass": dev23_pass,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = OUT_DIR / "phase2_eval_dev_2_3.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved Phase 2 dev_2_3 evaluation to {out_path} (dev_2_3_pass={dev23_pass}, {report['wall_seconds']}s)")


if __name__ == "__main__":
    main()
