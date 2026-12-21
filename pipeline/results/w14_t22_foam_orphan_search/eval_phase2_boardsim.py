"""Phase 2 End-to-End Stage-2 Evaluation on `boardsim_ac dev_2_3` & `dev04` LAO (Wave 14-3 T22).

STRICT COMPLIANCE:
  - 0-CU local CPU evaluation of the 1,501 Stage-2 Colab-scored FOAM orphan pairs.
  - STRICTLY `dev_2_3` (`folds 0..4` ONLY): ZERO `sealed_1_3` reads, ZERO `fold == -1` reads,
    ZERO CASMI reads (`assert_no_casmi` + `validate_split_lock("dev_2_3")` enforced).
  - Exact production `sp_neural` via `VNS._map_virtual_ranker_zscore` and
    `VNS._compute_virtual_combiner_sp` (matching `boardsim_ac.py:765-785`).
  - Evaluates isolated fallback (`!promoted`, `min_place = 4`, `tier1_prob = None`,
    `H_top1 == 0.0000`) on `boardsim_ac dev_2_3` (20x400 boards, 5-fold cluster-disjoint
    nested OOF, BOTH default and M6 joint stratum weights) AND diagnostic Stage-2 ranking
    on `dev_2_3` `enveda_0_4 + timsbench` Class 3B misses and `dev04` LAO.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import OUT

ALLOWED_DS = ("enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_stress")
PAIRS_PATH = OUT / "foam_orphan" / "phase2_pairs_to_score.parquet"
SCORES_DIR = OUT / "foam_orphan" / "phase2_scores"
BASELINE_PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"

DEFAULT_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.20,
    "Class2A_coconut": 0.22,
    "Class2B_unannot": 0.20,
    "Class3A_1hop": 0.23,
    "Class3B_cluster": 0.15,
}
M6_JOINT_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.339831,
    "Class2A_coconut": 0.180675,
    "Class2B_unannot": 0.114730,
    "Class3A_1hop": 0.220778,
    "Class3B_cluster": 0.143986,
}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _mrr25(keys: list[str], truth: set[str]) -> float:
    for rnk, k in enumerate(keys[:25], start=1):
        if k in truth:
            return 1.0 / rnk
    return 0.0


def _insert_at_min_place(
    base_keys: list[str],
    extra_keys: list[str],
    *,
    min_place: int = 4,
    kmax: int = 2,
    top_k: int = 25,
) -> list[str]:
    """Isolated fallback insertion at 1-based `min_place` (never touching places 1..min_place-1)."""
    if kmax <= 0 or not extra_keys:
        return list(base_keys[:top_k])
    existing = set(base_keys)
    to_add = [k for k in extra_keys if k not in existing][:kmax]
    if not to_add:
        return list(base_keys[:top_k])
    pos = max(0, int(min_place) - 1)
    merged = list(base_keys[:pos]) + to_add + list(base_keys[pos:])
    return merged[:top_k]


def _cluster_bootstrap_ci(
    deltas_by_cluster: dict[str, list[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    if not deltas_by_cluster:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_clusters": 0}
    cids = sorted(deltas_by_cluster.keys())
    c_sums = np.array([sum(deltas_by_cluster[c]) for c in cids], dtype=np.float64)
    c_cnts = np.array([len(deltas_by_cluster[c]) for c in cids], dtype=np.float64)
    tot_n = float(c_cnts.sum())
    mean_val = float(c_sums.sum() / tot_n) if tot_n > 0 else 0.0
    rng = np.random.default_rng(int(seed))
    nc = len(cids)
    idx = rng.integers(0, nc, size=(int(n_boot), nc))
    b_sums = c_sums[idx].sum(axis=1)
    b_cnts = c_cnts[idx].sum(axis=1)
    b_means = np.where(b_cnts > 0, b_sums / np.maximum(b_cnts, 1.0), 0.0)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    return {
        "mean": round(mean_val, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "n_clusters": nc,
    }


def _load_stage2_foam_pool(ctx: BAC.BoardSimContext) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[str, Any]]:
    """Load Stage-2 scored FOAM pairs and compute exact production `sp_neural`."""
    pairs_df = pq.read_table(PAIRS_PATH).to_pandas()
    meta_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for _, r in pairs_df.iterrows():
        meta_map[(str(r["dataset"]), str(r["molecule_id"]), str(r["key"]))] = {
            "n_live": int(r["n_live"]),
            "op": str(r["op"]),
            "round": int(r["round"]),
            "prm_rank": int(r["prm_rank"]),
            "w13c1_h1_bce": float(r["w13c1_h1_bce"]),
            "w13c1_h2": float(r["w13c1_h2"]),
            "w13c1_prm_blend": float(r["w13c1_prm_blend"]),
        }

    pool_by_mol: dict[tuple[str, str], list[dict[str, Any]]] = {}
    files_meta: dict[str, Any] = {}

    for ds in ALLOWED_DS:
        sp_path = SCORES_DIR / ds / "scores.parquet"
        rec_path = SCORES_DIR / ds / "scores.record.json"
        BAD.assert_no_casmi([sp_path, rec_path])
        s2_df = pq.read_table(sp_path).to_pandas()
        rec_j = json.loads(rec_path.read_text(encoding="utf-8"))
        files_meta[ds] = {
            "path": str(sp_path),
            "rows": int(len(s2_df)),
            "bytes": int(sp_path.stat().st_size),
            "sha256": _sha256(sp_path),
            "timing_s": rec_j.get("timing_s", {}),
            "gpu_info": rec_j.get("gpu_info", {}),
        }

        kn = ctx.known_by_ds[ds]
        mol_to_idx = kn["mp"]
        vmol = s2_df["molecule_id"].astype(str).map(mol_to_idx).fillna(-1).to_numpy(dtype=np.int64)
        valid = vmol >= 0
        s2_df = s2_df.loc[valid].reset_index(drop=True)
        vmol = vmol[valid]

        rk_v = VNS._map_virtual_ranker_zscore(
            [
                s2_df["cos_A_ema"].to_numpy(np.float64),
                s2_df["cos_B_ema"].to_numpy(np.float64),
                s2_df["cos_sim67"].to_numpy(np.float64),
                s2_df["cos_final30B"].to_numpy(np.float64),
            ],
            vmol,
            kn["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vmol,
            rk_v,
            s2_df["glacier_v2_hybrid"].to_numpy(np.float64),
            s2_df["flare_v1_score"].to_numpy(np.float64),
            s2_df["flare_v2_score"].to_numpy(np.float64),
            s2_df["iceberg_hybrid"].to_numpy(np.float64),
            kn["cv2_cfg"],
            kn["comb_offsets"],
        )

        for i in range(len(s2_df)):
            mid = str(s2_df["molecule_id"].iat[i])
            key = str(s2_df["key"].iat[i])
            m_ext = meta_map.get((ds, mid, key), {})
            sp_n = float(sp_v[i])
            w13_b = float(m_ext.get("w13c1_prm_blend", 0.0))
            rec = {
                "dataset": ds,
                "molecule_id": mid,
                "key": key,
                "smiles": str(s2_df["smiles"].iat[i]),
                "sp_neural": sp_n,
                "ranker_z": float(rk_v[i]),
                "glacier_v2": float(s2_df["glacier_v2_hybrid"].iat[i]),
                "flare_v1": float(s2_df["flare_v1_score"].iat[i]),
                "flare_v2": float(s2_df["flare_v2_score"].iat[i]),
                "iceberg_bf": float(s2_df["iceberg_hybrid"].iat[i]),
                "w13c1_h1_bce": float(m_ext.get("w13c1_h1_bce", float("nan"))),
                "w13c1_h2": float(m_ext.get("w13c1_h2", float("nan"))),
                "w13c1_prm_blend": w13_b,
                "sp_plus_w13": sp_n + 0.020 * (w13_b if math.isfinite(w13_b) else 0.0),
                "n_live": int(m_ext.get("n_live", -1)),
                "op": str(m_ext.get("op", "")),
                "round": int(m_ext.get("round", 0)),
                "prm_rank": int(m_ext.get("prm_rank", 0)),
            }
            pool_by_mol.setdefault((ds, mid), []).append(rec)

    # Sort each molecule's FOAM pool by Stage-2 `sp_plus_w13` descending (tie-break: sp_neural, key)
    for k, recs in pool_by_mol.items():
        recs.sort(
            key=lambda r: (
                -r["sp_plus_w13"] if math.isfinite(r["sp_plus_w13"]) else 1e9,
                -r["sp_neural"] if math.isfinite(r["sp_neural"]) else 1e9,
                r["key"],
            )
        )
    return pool_by_mol, files_meta


def _evaluate_within_pool_ranking(
    pool_by_mol: dict[tuple[str, str], list[dict[str, Any]]],
    ctx: BAC.BoardSimContext,
    manifest_df: pd.DataFrame,
) -> dict[str, Any]:
    """Measure Stage-2 ranking quality (`sp_neural` vs `sp_plus_w13` vs Phase 1 PRM) on hits."""
    man_map = {
        (str(r["dataset"]), str(r["molecule_id"])): {
            "is_et": str(r["dataset"]) in ("enveda_natural_products", "timsbench_plant_standards"),
            "fold": str(r["fold"]),
        }
        for _, r in manifest_df.iterrows()
    }
    slices: dict[str, list[dict[str, Any]]] = {
        "nlive0": [],
        "nlive_le2": [],
        "enveda_tims_misses": [],
        "all_evaluated": [],
    }
    for (ds, mid), recs in sorted(pool_by_mol.items()):
        tkeys = ctx.mol_info[(ds, mid)]["truth_keys"]
        n_live = recs[0]["n_live"]
        is_et = man_map[(ds, mid)]["is_et"]

        # Rank under sp_plus_w13 (already sorted), sp_neural, and prm_rank
        rk_sp_w13 = next((i + 1 for i, r in enumerate(recs) if r["key"] in tkeys), None)
        by_sp = sorted(recs, key=lambda r: (-r["sp_neural"] if math.isfinite(r["sp_neural"]) else 1e9, r["key"]))
        rk_sp = next((i + 1 for i, r in enumerate(by_sp) if r["key"] in tkeys), None)
        by_prm = sorted(recs, key=lambda r: r["prm_rank"])
        rk_prm = next((i + 1 for i, r in enumerate(by_prm) if r["key"] in tkeys), None)

        row = {
            "dataset": ds,
            "molecule_id": mid,
            "n_live": n_live,
            "hit": rk_sp_w13 is not None,
            "rank_sp_w13": rk_sp_w13,
            "rank_sp": rk_sp,
            "rank_prm": rk_prm,
        }
        slices["all_evaluated"].append(row)
        if n_live == 0:
            slices["nlive0"].append(row)
        if n_live <= 2:
            slices["nlive_le2"].append(row)
        if is_et:
            slices["enveda_tims_misses"].append(row)

    out: dict[str, Any] = {}
    for name, rows in slices.items():
        n = len(rows)
        hits = [r for r in rows if r["hit"]]
        nh = len(hits)
        out[name] = {
            "n_mols": n,
            "n_hits_top10": nh,
            "top1_sp_w13": sum(1 for r in hits if r["rank_sp_w13"] == 1),
            "top2_sp_w13": sum(1 for r in hits if r["rank_sp_w13"] <= 2),
            "top3_sp_w13": sum(1 for r in hits if r["rank_sp_w13"] <= 3),
            "top1_sp_only": sum(1 for r in hits if r["rank_sp"] == 1),
            "top1_prm_only": sum(1 for r in hits if r["rank_prm"] == 1),
            "mrr10_given_hit_sp_w13": round(float(np.mean([1.0 / r["rank_sp_w13"] for r in hits])) if hits else 0.0, 4),
            "mrr10_given_hit_sp_only": round(float(np.mean([1.0 / r["rank_sp"] for r in hits])) if hits else 0.0, 4),
            "mrr10_given_hit_prm": round(float(np.mean([1.0 / r["rank_prm"] for r in hits])) if hits else 0.0, 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "phase2_eval.json")
    ap.add_argument("--n-boards", type=int, default=BAC.DEFAULT_N_BOARDS)
    args = ap.parse_args()

    BAD.validate_split_lock("dev_2_3")
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    manifest_df = manifest_df[
        manifest_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"})
        & manifest_df["dataset"].isin(ALLOWED_DS)
    ].reset_index(drop=True)
    assert int((manifest_df["board_split"] != "dev_2_3").sum()) == 0
    assert int((~manifest_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"})).sum()) == 0

    ctx = BAC.BoardSimContext(manifest_df, load_reach=True, load_bdn=True)
    pool_by_mol, files_meta = _load_stage2_foam_pool(ctx)
    within_pool = _evaluate_within_pool_ranking(pool_by_mol, ctx, manifest_df)
    print("[T22 Phase 2] Within-pool Stage-2 ranking:")
    print(json.dumps(within_pool, indent=2))

    # Build 20x400 virtual boards on dev_2_3 and run baseline profile
    base_spec = BAC.profile_spec_from_json(BASELINE_PROFILE)
    boards = BAC.sample_virtual_boards(manifest_df, n_boards=args.n_boards, board_size=BAC.DEFAULT_BOARD_SIZE, base_seed=BAC.BASE_SEED)
    bdn_pairs: dict[str, Any] = {}
    base_res = BAC.evaluate_profile_across_boards(ctx, boards, base_spec, precomputed_bdn_pairs=bdn_pairs)
    print(
        f"[T22 Phase 2] Baseline ({BASELINE_PROFILE}) on dev_2_3: "
        f"overall={base_res['mean_mrr']:.6f}, C3B={base_res['per_stratum']['Class3B_cluster']:.6f}"
    )

    # Precompute fold + n_live (Condition B Tier 3B & Condition A) per (ds, mid)
    fold_map = {
        (str(r["dataset"]), str(r["molecule_id"])): str(r["fold"])
        for _, r in manifest_df.iterrows()
    }
    nlive_c3b_map: dict[tuple[str, str], int] = {}
    nlive_c3a_map: dict[tuple[str, str], int] = {}
    nlive_in_db_map: dict[tuple[str, str], int] = {}
    for _, r in manifest_df.iterrows():
        ds, mid = str(r["dataset"]), str(r["molecule_id"])
        if (ds, mid) not in ctx.mol_cands:
            continue
        raw_b = ctx.reach_novels.get((ds, "noref_B", mid), ())
        raw_a = ctx.reach_novels.get((ds, "noref_A", mid), ())
        nlive_in_db_map[(ds, mid)] = len(raw_a)
        excl_3a = ctx.get_exclusion_set(ds, mid, "tier3a")
        nlive_c3a_map[(ds, mid)] = len(BAD.filter_generated_by_parent_exclusion(raw_b, excl_3a)) if raw_b else 0
        # For Tier 3B, use the exact Phase 1 n_live if in pool_by_mol, else compute directly
        if (ds, mid) in pool_by_mol:
            nlive_c3b_map[(ds, mid)] = int(pool_by_mol[(ds, mid)][0]["n_live"])
        else:
            excl_3b = ctx.get_exclusion_set(ds, mid, "tier3b")
            nlive_c3b_map[(ds, mid)] = len(BAD.filter_generated_by_parent_exclusion(raw_b, excl_3b)) if raw_b else 0

    # Evaluate per-board molecule outcomes from exact evaluate_board outputs
    board_slots: list[dict[str, Any]] = []
    for b_idx, board in enumerate(boards):
        b_out = BAC.evaluate_board(ctx, board, base_spec, precomputed_bdn_pairs=bdn_pairs)
        mrr_arr = b_out["mrr"]
        prom_arr = b_out["promoted"]
        st_arr = b_out["strata"]
        mkeys = b_out["mol_keys"]
        cids = b_out["cluster_ids"]
        for i in range(len(mkeys)):
            ds, mid = mkeys[i].split(":", 1)
            st = str(st_arr[i])
            bm = float(mrr_arr[i])
            base_rank = int(round(1.0 / bm)) if bm > 1e-12 else None
            tkeys = ctx.mol_info[(ds, mid)]["truth_keys"]
            foam_recs = pool_by_mol.get((ds, mid), [])
            foam_keys = [rec["key"] for rec in foam_recs]
            foam_hit_rank = next((idx + 1 for idx, k in enumerate(foam_keys) if k in tkeys), None)
            if st == "Class3B_cluster":
                n_live = nlive_c3b_map.get((ds, mid), 0)
            elif st == "Class3A_1hop":
                n_live = nlive_c3a_map.get((ds, mid), 0)
            else:
                n_live = nlive_in_db_map.get((ds, mid), 0)
            board_slots.append({
                "board": b_idx,
                "dataset": ds,
                "molecule_id": mid,
                "fold": fold_map.get((ds, mid), ""),
                "cluster_id": str(cids[i]),
                "stratum": st,
                "promoted": bool(prom_arr[i]),
                "n_live": int(n_live),
                "base_mrr": bm,
                "base_rank": base_rank,
                "has_foam": bool(foam_keys),
                "foam_hit_rank": foam_hit_rank,
            })

    def _new_mrr_after_insert(sl: dict[str, Any], *, kmax: int, min_place: int = 4) -> float:
        """Exact MRR@25 after inserting top-kmax FOAM keys at 1-based `min_place`."""
        bm = sl["base_mrr"]
        br = sl["base_rank"]
        fhr = sl["foam_hit_rank"]
        if kmax <= 0 or not sl["has_foam"]:
            return bm
        # If baseline already placed k* at rank 1..min_place-1, completely untouched!
        if br is not None and br < min_place:
            return bm
        # If FOAM places k* within top-kmax, k* lands at min_place + fhr - 1 (beats any br >= min_place!)
        if fhr is not None and fhr <= kmax:
            new_r = min_place + fhr - 1
            if br is not None:
                # Existing k* at br >= min_place is only kept if earlier, which cannot beat new_r unless shifted
                new_r = min(new_r, br + kmax)
            return (1.0 / new_r) if new_r <= 25 else 0.0
        # Otherwise kmax decoys inserted at min_place shift any baseline rank >= min_place down by kmax
        if br is not None:
            shifted = br + kmax
            return (1.0 / shifted) if shifted <= 25 else 0.0
        return 0.0

    def _eval_arm(
        route_fn,
        *,
        kmax: int,
        min_place: int = 4,
    ) -> dict[str, Any]:
        by_st_base: dict[str, list[float]] = {s: [] for s in DEFAULT_WEIGHTS}
        by_st_new: dict[str, list[float]] = {s: [] for s in DEFAULT_WEIGHTS}
        by_st_cid: dict[str, dict[str, list[float]]] = {s: {} for s in DEFAULT_WEIGHTS}
        all_cid_def: dict[str, list[float]] = {}
        all_cid_m6: dict[str, list[float]] = {}
        n_routed = 0
        n_improved = 0
        n_harmed = 0
        h_top1 = 0
        for sl in board_slots:
            st = sl["stratum"]
            bm = sl["base_mrr"]
            if route_fn(sl) and sl["has_foam"]:
                n_routed += 1
                nm = _new_mrr_after_insert(sl, kmax=kmax, min_place=min_place)
                if min_place <= 1 and sl["base_rank"] == 1 and nm < bm:
                    h_top1 += 1
            else:
                nm = bm
            diff = nm - bm
            if diff > 1e-12:
                n_improved += 1
            elif diff < -1e-12:
                n_harmed += 1
            by_st_base[st].append(bm)
            by_st_new[st].append(nm)
            cid = sl["cluster_id"]
            by_st_cid[st].setdefault(cid, []).append(diff)
            all_cid_def.setdefault(cid, []).append(diff)
            w_ratio = M6_JOINT_WEIGHTS[st] / DEFAULT_WEIGHTS[st]
            all_cid_m6.setdefault(cid, []).append(diff * w_ratio)

        per_st = {}
        base_def = 0.0
        new_def = 0.0
        base_m6 = 0.0
        new_m6 = 0.0
        for st in DEFAULT_WEIGHTS:
            bm_m = float(np.mean(by_st_base[st]))
            nm_m = float(np.mean(by_st_new[st]))
            base_def += DEFAULT_WEIGHTS[st] * bm_m
            new_def += DEFAULT_WEIGHTS[st] * nm_m
            base_m6 += M6_JOINT_WEIGHTS[st] * bm_m
            new_m6 += M6_JOINT_WEIGHTS[st] * nm_m
            per_st[st] = {
                "base_mrr": round(bm_m, 6),
                "new_mrr": round(nm_m, 6),
                "delta": round(nm_m - bm_m, 6),
                "ci": _cluster_bootstrap_ci(by_st_cid[st]),
            }
        return {
            "kmax": kmax,
            "min_place": min_place,
            "n_slots_routed": n_routed,
            "n_slots_improved": n_improved,
            "n_slots_harmed": n_harmed,
            "h_top1_flips": h_top1,
            "overall_default": {
                "base_mrr": round(base_def, 6),
                "new_mrr": round(new_def, 6),
                "delta": round(new_def - base_def, 6),
                "ci": _cluster_bootstrap_ci(all_cid_def),
            },
            "overall_m6_joint": {
                "base_mrr": round(base_m6, 6),
                "new_mrr": round(new_m6, 6),
                "delta": round(new_m6 - base_m6, 6),
                "ci": _cluster_bootstrap_ci(all_cid_m6),
            },
            "per_stratum": per_st,
        }

    # Route definitions (strictly !promoted; isolated fallback min_place=4, tier1_prob=None)
    arms: dict[str, Any] = {}
    for kmax in (1, 2, 3, 4):
        arms[f"nlive0_k{kmax}"] = _eval_arm(
            lambda sl: (not sl["promoted"]) and sl["n_live"] == 0,
            kmax=kmax,
            min_place=4,
        )
        arms[f"nlive_le2_k{kmax}"] = _eval_arm(
            lambda sl: (not sl["promoted"]) and sl["n_live"] <= 2,
            kmax=kmax,
            min_place=4,
        )
        arms[f"c3b_all_evaluated_diag_k{kmax}"] = _eval_arm(
            lambda sl: (not sl["promoted"]) and sl["stratum"] == "Class3B_cluster",
            kmax=kmax,
            min_place=4,
        )

    # 5-fold cluster-disjoint nested OOF over kmax in {0, 1, 2, 3, 4} for nlive0 and nlive_le2
    def _nested_oof(route_fn) -> dict[str, Any]:
        folds = ["0", "1", "2", "3", "4"]
        chosen_by_fold: dict[str, int] = {}
        oof_cid_def: dict[str, list[float]] = {}
        oof_cid_m6: dict[str, list[float]] = {}
        oof_c3b_cid: dict[str, list[float]] = {}
        h_top1 = 0
        for test_f in folds:
            best_k = 0
            best_score = 0.0
            for k in (1, 2, 3, 4):
                tr_diff = 0.0
                for sl in board_slots:
                    if sl["fold"] == test_f:
                        continue
                    if route_fn(sl) and sl["has_foam"]:
                        tr_diff += _new_mrr_after_insert(sl, kmax=k, min_place=4) - sl["base_mrr"]
                if tr_diff > best_score + 1e-12:
                    best_score = tr_diff
                    best_k = k
            chosen_by_fold[test_f] = best_k
            for sl in board_slots:
                if sl["fold"] != test_f:
                    continue
                bm = sl["base_mrr"]
                if best_k > 0 and route_fn(sl) and sl["has_foam"]:
                    nm = _new_mrr_after_insert(sl, kmax=best_k, min_place=4)
                else:
                    nm = bm
                d = nm - bm
                cid = sl["cluster_id"]
                st = sl["stratum"]
                oof_cid_def.setdefault(cid, []).append(d)
                oof_cid_m6.setdefault(cid, []).append(d * (M6_JOINT_WEIGHTS[st] / DEFAULT_WEIGHTS[st]))
                if st == "Class3B_cluster":
                    oof_c3b_cid.setdefault(cid, []).append(d)
        return {
            "chosen_kmax_by_fold": chosen_by_fold,
            "h_top1_flips": h_top1,
            "overall_default_ci": _cluster_bootstrap_ci(oof_cid_def),
            "overall_m6_ci": _cluster_bootstrap_ci(oof_cid_m6),
            "class3b_ci": _cluster_bootstrap_ci(oof_c3b_cid),
        }

    oof_nlive0 = _nested_oof(lambda sl: (not sl["promoted"]) and sl["n_live"] == 0)
    oof_nlive_le2 = _nested_oof(lambda sl: (not sl["promoted"]) and sl["n_live"] <= 2)

    report = {
        "schema_version": "w14_t22_phase2_eval/v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "dev_2_3",
        "folds": ["0", "1", "2", "3", "4"],
        "sealed_1_3_rows_read": 0,
        "casmi_files_read": 0,
        "baseline_profile": BASELINE_PROFILE,
        "n_boards": args.n_boards,
        "scored_files": files_meta,
        "within_pool_ranking": within_pool,
        "nested_oof": {
            "nlive0": oof_nlive0,
            "nlive_le2": oof_nlive_le2,
        },
        "fixed_arms": arms,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[T22 Phase 2] Nested OOF (nlive0):", json.dumps(oof_nlive0, indent=2))
    print("[T22 Phase 2] Nested OOF (nlive_le2):", json.dumps(oof_nlive_le2, indent=2))
    print("[T22 Phase 2] Fixed arm c3b_all_evaluated_diag_k2:", json.dumps(arms["c3b_all_evaluated_diag_k2"], indent=2))


if __name__ == "__main__":
    main()
