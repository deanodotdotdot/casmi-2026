"""Idea #46 Phase 0 Kill-Test Audit:
Selective Crowded-Light Shortlist Expansion (K = 100 -> 250 on <= 350 Da formulas with >= 1,000 index isomers).

Checks exact answer coverage in K=100 shortlist vs outside shortlist (ranks > 100 and exact 101..250)
across enveda_0_4, timsbench, public_np_0_4, np_0_4, np_cho, gnps_0_4, and dev_pubchem_only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)


def load_index_isomer_counts() -> tuple[np.ndarray, np.ndarray]:
    idx_dir = INPUTS / "formula_to_isomer" / "index"
    fkeys = np.load(idx_dir / "formula_keys.npy", mmap_mode="r")
    fstarts = np.load(idx_dir / "formula_starts.npy", mmap_mode="r")
    counts = np.diff(fstarts).astype(np.int64)
    return fkeys, counts


def lookup_formula_counts(fkeys_idx: np.ndarray, counts_idx: np.ndarray, query_keys: np.ndarray) -> np.ndarray:
    q = np.asarray(query_keys, dtype=fkeys_idx.dtype)
    pos = np.searchsorted(fkeys_idx, q)
    in_bounds = pos < len(fkeys_idx)
    out = np.zeros(len(q), dtype=np.int64)
    valid = in_bounds.copy()
    valid[in_bounds] = fkeys_idx[pos[in_bounds]] == q[in_bounds]
    out[valid] = counts_idx[pos[valid]]
    return out


def main() -> None:
    cube_dir = INPUTS / "dev04_cube"
    manifest, molecules, base, channels = DC.load_cube(cube_dir, channels=["ranker_ens4"])
    fkeys_idx, counts_idx = load_index_isomer_counts()

    base = base.copy()
    base["n_formula_isomers"] = lookup_formula_counts(fkeys_idx, counts_idx, base["formula_key"].to_numpy())

    # Top-1 formula_key per molecule (minimum formula_rank)
    top1 = (
        base.sort_values(["molecule_id", "formula_rank"], kind="mergesort")
        .drop_duplicates("molecule_id", keep="first")
        .set_index("molecule_id")["n_formula_isomers"]
    )
    max_iso = base.groupby("molecule_id")["n_formula_isomers"].max()
    ans_in_sl = base[base["in_shortlist"] & base["is_answer"]].groupby("molecule_id").size() > 0
    ans_in_cube = base[base["is_answer"]].groupby("molecule_id").size() > 0

    # Estimate total candidates per molecule: exact from candidates.parquet if present, else sum of index isomer counts over top formulas
    truth_by_mol = judge._load_truth_keys(DATASETS, base=base)
    full_cand_count: dict[str, int] = {}
    ans_in_full_cands: dict[str, bool] = {}

    for ds in DATASETS:
        cand_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "formula_to_isomer" / "candidates.parquet"
        if cand_p.is_file():
            cdf = pq.read_table(cand_p, columns=["molecule_id", "key"]).to_pandas()
            for m, c in cdf.groupby("molecule_id").size().items():
                full_cand_count[str(m)] = int(c)
            ds_mols = set(molecules.loc[(molecules["dataset"] == ds) & molecules["is_dev04"].astype(bool), "molecule_id"].astype(str))
            need_check = {m for m in ds_mols if not bool(ans_in_cube.get(m, False))}
            if need_check:
                sub_c = cdf[cdf["molecule_id"].astype(str).isin(need_check)]
                for mid, grp in sub_c.groupby("molecule_id"):
                    mid_s = str(mid)
                    tkeys = truth_by_mol.get(mid_s, set())
                    ans_in_full_cands[mid_s] = bool(grp["key"].astype(str).isin(tkeys).any()) if tkeys else False
        else:
            # Estimate total candidates from sum of unique formula isomer counts in base_candidates
            sub_b = base[base["dataset"] == ds].drop_duplicates(["molecule_id", "formula_key"])
            for m, c in sub_b.groupby("molecule_id")["n_formula_isomers"].sum().items():
                full_cand_count[str(m)] = int(c)

    mols = molecules.copy()
    mols["top1_formula_isomers"] = mols["molecule_id"].map(top1).fillna(0).astype(np.int64)
    mols["max_formula_isomers"] = mols["molecule_id"].map(max_iso).fillna(0).astype(np.int64)
    mols["full_cand_count"] = mols["molecule_id"].map(full_cand_count).fillna(0).astype(np.int64)
    mols["ans_in_sl"] = mols["molecule_id"].map(ans_in_sl).fillna(False).astype(bool)
    mols["ans_in_cube"] = mols["molecule_id"].map(ans_in_cube).fillna(False).astype(bool)
    mols["ans_in_cube_beyond_sl"] = mols["ans_in_cube"] & (~mols["ans_in_sl"])
    mols["ans_known_missing"] = [
        (not bool(ic)) and (str(m) in ans_in_full_cands) and (not ans_in_full_cands[str(m)])
        for m, ic in zip(mols["molecule_id"], mols["ans_in_cube"])
    ]
    # Absolute upper bound on rank > 100 (includes any molecule missing from cube where full candidates.parquet is absent)
    mols["ans_not_in_sl_upper_bound"] = (~mols["ans_in_sl"]) & (~mols["ans_known_missing"])

    mols["is_light_le350"] = mols["neutral_mass"].to_numpy(np.float64) <= 350.0
    mols["is_crowded_top1"] = mols["top1_formula_isomers"] >= 1000
    mols["is_crowded_any"] = mols["max_formula_isomers"] >= 1000
    mols["crowded_light_top1"] = mols["is_light_le350"] & mols["is_crowded_top1"]
    mols["crowded_light_any"] = mols["is_light_le350"] & mols["is_crowded_any"]

    # Also compute exact pre-shortlist rank inside dev04_cube for ans_in_cube_beyond_sl rows
    # (exact wave_d_s4_t1a pre-shortlist score: prior + a * formula_llr_fix3 + b * cos_ens4_zscore_mean)
    from pipeline.isomer_rank import combiner
    w_ship = combiner.resolve(judge.ENS4_WEIGHT_SET)
    a_w, b_w = float(w_ship["a"]), float(w_ship["b"])
    rk_z = channels["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(np.float64)
    base["pre_sl_score"] = (
        np.nan_to_num(base["prior"].to_numpy(np.float64), nan=0.0)
        + a_w * np.nan_to_num(base["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
        + b_w * np.nan_to_num(rk_z, nan=0.0)
    )
    ord_b = base.sort_values(["molecule_id", "pre_sl_score", "formula_rank"], ascending=[True, False, True], kind="mergesort")
    ord_b["pre_sl_rank"] = ord_b.groupby("molecule_id").cumcount() + 1
    ans_rank_map = ord_b[ord_b["is_answer"]].drop_duplicates("molecule_id", keep="first").set_index("molecule_id")["pre_sl_rank"]
    mols["ans_pre_sl_rank"] = mols["molecule_id"].map(ans_rank_map)

    masks = judge.build_slice_masks(mols, tier="dev04")
    slices_to_report = [
        "enveda_0_4",
        "timsbench",
        "public_np_0_4",
        "np_0_4",
        "np_cho",
        "gnps_0_4",
        "dev_0_4",
        "dev_pubchem_only",
    ]

    report: dict[str, Any] = {"exact_wave_d_s4_t1a_pre_shortlist": {}}
    for def_name, cl_col in [
        ("top1_formula_isomers>=1000 & mass<=350", "crowded_light_top1"),
        ("any_formula_isomers>=1000 & mass<=350", "crowded_light_any"),
    ]:
        rep_exact: dict[str, Any] = {}
        for sname in slices_to_report:
            cl = mols[masks[sname] & mols[cl_col]]
            n_cl = len(cl)
            r = cl["ans_pre_sl_rank"]
            le100 = int((r <= 100).sum())
            r101_250 = int(((r > 100) & (r <= 250)).sum())
            gt250 = int((r > 250).sum())
            miss = int(r.isna().sum())
            net_new_pairs = int(np.minimum(np.maximum(cl["full_cand_count"].to_numpy() - 100, 0), 150).sum())
            rep_exact[sname] = {
                "n_slice": int(masks[sname].sum()),
                "n_crowded_light": n_cl,
                "ans_le_100": le100,
                "ans_101_250": r101_250,
                "ans_gt_250": gt250,
                "ans_missing_from_cube": miss,
                "pct_101_250": round(100.0 * r101_250 / n_cl, 4) if n_cl else 0.0,
                "pct_upper_bound_101_250_plus_miss": round(100.0 * (r101_250 + miss) / n_cl, 4) if n_cl else 0.0,
                "net_new_pairs_101_250": net_new_pairs,
            }
        report["exact_wave_d_s4_t1a_pre_shortlist"][def_name] = rep_exact
    print("=== Idea #46 Phase 0 Audit (<= 350 Da, >= 1,000 Index Isomers) ===")
    for def_name, cl_col in [
        ("top1_formula_isomers>=1000 & mass<=350", "crowded_light_top1"),
        ("any_formula_isomers>=1000 & mass<=350", "crowded_light_any"),
    ]:
        print(f"\n--- Definition: {def_name} ---")
        print(
            f"{'Slice':18s} | {'n_slice':7s} | {'n_CL':5s} | {'CL_in_SL':8s} | {'CL_cube>100':11s} | {'CL_missCube':11s} | {'pct_cube>100':12s} | {'pct_UB_all>100':14s} | {'net_new_pairs(101..250)':23s}"
        )
        rep_def: dict[str, Any] = {}
        for sname in slices_to_report:
            sm = masks[sname]
            sub = mols[sm]
            cl = sub[sub[cl_col]]
            n_cl = len(cl)
            in_sl = int(cl["ans_in_sl"].sum())
            cube_gt100 = int(cl["ans_in_cube_beyond_sl"].sum())
            miss_cube = int((~cl["ans_in_cube"]).sum())
            ub_gt100 = int(cl["ans_not_in_sl_upper_bound"].sum())
            pct_cube = (100.0 * cube_gt100 / n_cl) if n_cl > 0 else 0.0
            pct_ub = (100.0 * ub_gt100 / n_cl) if n_cl > 0 else 0.0
            net_new_pairs = int(np.minimum(np.maximum(cl["full_cand_count"].to_numpy() - 100, 0), 150).sum())
            print(
                f"{sname:18s} | {len(sub):7d} | {n_cl:5d} | {in_sl:8d} | {cube_gt100:11d} | {miss_cube:11d} | {pct_cube:11.2f}% | {pct_ub:13.2f}% | {net_new_pairs:23,d}"
            )
            rep_def[sname] = {
                "n_slice": int(len(sub)),
                "n_crowded_light": n_cl,
                "cl_ans_in_sl": in_sl,
                "cl_ans_in_cube_beyond_sl": cube_gt100,
                "cl_ans_missing_from_cube": miss_cube,
                "cl_ans_upper_bound_beyond_sl": ub_gt100,
                "pct_cl_cube_beyond_sl": round(pct_cube, 4),
                "pct_cl_upper_bound_beyond_sl": round(pct_ub, 4),
                "net_new_pairs_101_250": net_new_pairs,
            }
        report[def_name] = rep_def

    # Detailed list of np_0_4 crowded-light molecules with answer NOT in shortlist
    np_mask = masks["np_0_4"]
    cl_np_out = mols[np_mask & mols["crowded_light_any"] & (~mols["ans_in_sl"])]
    print(f"\nnp_0_4 crowded-light (any formula >=1000, <=350 Da) molecules with answer NOT in K=100 shortlist: {len(cl_np_out)}")
    if len(cl_np_out) > 0:
        rows_out = []
        for row in cl_np_out.itertuples(index=False):
            mid = str(row.molecule_id)
            sub_m = base[base["molecule_id"] == mid]
            ans_rank_in_cube = None
            if bool(row.ans_in_cube):
                ord_m = sub_m.sort_values(["pre_sl_score", "formula_rank"], ascending=[False, True], kind="mergesort")
                pos = np.flatnonzero(ord_m["is_answer"].to_numpy(bool))
                if len(pos) > 0:
                    ans_rank_in_cube = int(pos[0] + 1)
            rows_out.append({
                "dataset": row.dataset,
                "molecule_id": mid,
                "mass": round(float(row.neutral_mass), 1),
                "top1_iso": int(row.top1_formula_isomers),
                "max_iso": int(row.max_formula_isomers),
                "n_cube_rows": int(len(sub_m)),
                "pubchem_only": bool(row.pubchem_only),
                "ans_in_cube": bool(row.ans_in_cube),
                "ans_rank_in_cube": ans_rank_in_cube,
            })
        df_out = pd.DataFrame(rows_out)
        print(df_out.to_string(index=False))
        report["np_0_4_crowded_light_not_in_sl_details"] = rows_out

    out_path = OUT_DIR / "idea46_phase0_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
