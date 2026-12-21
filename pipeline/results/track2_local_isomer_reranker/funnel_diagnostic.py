"""Step-1 Funnel Loss Diagnostic for deep_reach on dev04 (read-only over score_cache)."""
from __future__ import annotations

import argparse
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

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import OUT

LOG2 = math.log(2.0)


def known_pure_sp_plus_f(row: dict[str, Any]) -> float:
    if "sp_plus_f" in row and row["sp_plus_f"] is not None:
        v = float(row["sp_plus_f"])
        if math.isfinite(v):
            return v
    sp = float(row.get("spectral", 0.0) or 0.0)
    frag = float(row.get("fragment", 0.0) or 0.0)
    ana = float(row.get("analogue", 0.0) or 0.0)
    fm = float(row.get("formula", 0.0) or 0.0)
    return (sp - frag - ana) + fm


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Step-1 Funnel Loss Diagnostic for deep_reach on dev04.")
    ap.add_argument("--deep-reach-dir", type=Path, default=OUT / "track3_deep_reach", help="Path to deep_reach build dir containing score_cache/ and base_a/")
    ap.add_argument("--stage1-reach-json", type=Path, default=None, help="Optional path to stage1_reach_np04.json")
    args = ap.parse_args(argv)

    deep_reach_dir = args.deep_reach_dir.expanduser().resolve()
    SCORE_CACHE = deep_reach_dir / "score_cache"
    BASE_A = deep_reach_dir / "base_a"
    STAGE1_REACH_JSON = args.stage1_reach_json.expanduser().resolve() if args.stage1_reach_json else (ROOT / "pipeline/results/track3_deep_reach/stage1_reach_np04.json")

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)

    mol_meta = molecules.set_index("molecule_id").to_dict(orient="index")

    stage1_raw = json.loads(STAGE1_REACH_JSON.read_text(encoding="utf-8")) if STAGE1_REACH_JSON.is_file() else {}
    print("=== Stage-1 Raw Reach (from deep_reach stage1_reach_np04.json) ===")
    if stage1_raw:
        for k, v in stage1_raw.items():
            if isinstance(v, dict) and "n_total" in v:
                print(f"  {k}: n={v['n_total']}, union={v.get('union_hit')} ({v.get('union_rate', 0)*100:.1f}%)")

    mode = "noref"
    records: list[dict[str, Any]] = []
    cand_records: list[dict[str, Any]] = []

    for ds in DC.DEV_DATASETS:
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = known["mols"]
        if not mols:
            continue
        mol_to_idx = {str(m): i for i, m in enumerate(mols)}

        gen_data = json.loads((SCORE_CACHE / f"{ds}_{mode}_gen_v1.json").read_text(encoding="utf-8"))
        mB = gen_data["mB"]

        score_df = pq.read_table(SCORE_CACHE / f"{ds}_stage2_scores.parquet").to_pandas()
        vmol = score_df["molecule_id"].astype(str).map(mol_to_idx)
        valid_mask = vmol.notna().to_numpy()
        score_df = score_df.loc[valid_mask].reset_index(drop=True)
        vmol_arr = vmol.loc[valid_mask].to_numpy(np.int64)

        rk_v = VNS._map_virtual_ranker_zscore(
            [
                score_df["cos_A_ema"].to_numpy(np.float64),
                score_df["cos_B_ema"].to_numpy(np.float64),
                score_df["cos_sim67"].to_numpy(np.float64),
                score_df["cos_final30B"].to_numpy(np.float64),
            ],
            vmol_arr,
            known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vmol_arr,
            rk_v,
            score_df["glacier_v2"].to_numpy(np.float64),
            score_df["flare_v1"].to_numpy(np.float64),
            score_df["flare_v2"].to_numpy(np.float64),
            score_df["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"],
            known["comb_offsets"],
        )
        score_df["rk_v"] = rk_v
        score_df["sp_neural"] = sp_v
        smap: dict[tuple[str, str], dict[str, float]] = {}
        for row in score_df.itertuples(index=False):
            smap[(str(row.molecule_id), str(row.key))] = {
                "sp_neural": float(row.sp_neural),
                "rk_v": float(row.rk_v),
                "cos_A_ema": float(row.cos_A_ema),
                "cos_B_ema": float(row.cos_B_ema),
                "cos_sim67": float(row.cos_sim67),
                "cos_final30B": float(row.cos_final30B),
                "glacier_v2": float(row.glacier_v2),
                "flare_v1": float(row.flare_v1),
                "flare_v2": float(row.flare_v2),
                "iceberg_bf": float(row.iceberg_bf),
            }

        # Load base_a ranked table (same live wave_d_s4_t1a baseline used by deep_reach)
        bdir = BASE_A / mode / ds
        mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {
            str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
            for mid, grp in rk_df.groupby("molecule_id", sort=False)
        }

        for mid in mols:
            df_m = by_mid.get(mid)
            tkeys = truth.get(mid, set())
            if df_m is None or df_m.empty:
                continue
            df_base = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True)
            known_rows = df_base.to_dict(orient="records")
            known_sp = [known_pure_sp_plus_f(r) for r in known_rows]
            fin_top5 = [x for x in known_sp[:5] if math.isfinite(x)]
            fin_all = [x for x in known_sp if math.isfinite(x)]
            ref_sp_top5 = max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0)
            max_known_sp = max(fin_all) if fin_all else 0.0

            fk_to_f: dict[int, float] = {}
            for kr in known_rows:
                fki = int(kr["formula_key"])
                if fki not in fk_to_f:
                    fk_to_f[fki] = float(kr.get("formula", 0.0) or 0.0)
            default_f = fk_to_f[int(known_rows[0]["formula_key"])] if known_rows else 0.0

            gen_list = mB.get(mid, [])
            in_mB_true = False
            in_scored_true = False
            pass_gate_true = False
            reject_reason = ""
            true_sources = ""

            elig = []
            all_scored = []
            for g in gen_list:
                gk = str(g["key"])
                is_true = gk in tkeys
                if is_true:
                    in_mB_true = True
                sc = smap.get((mid, gk))
                if sc is None or not math.isfinite(sc["sp_neural"]):
                    continue
                if is_true:
                    in_scored_true = True
                f_val = fk_to_f.get(int(g["formula_key"]), default_f)
                sp_plus_f = sc["sp_neural"] + f_val
                has_v1 = bool(g.get("has_vnp1", False))
                has_v2 = bool(g.get("has_vnp2", False))
                has_rg = bool(g.get("has_regio", False))
                modcos = float(g.get("parent_modcos", 0.0) or 0.0)
                n_mp = int(g.get("parent_n_matched", 0) or 0)
                n_rt = int(g.get("n_routes", 1) or 1)
                n_src = int(has_v1) + int(has_v2) + int(has_rg)

                pass_v1 = has_v1 and modcos >= 0.65 and n_mp >= 2 and (not fin_all or sp_plus_f >= max_known_sp - 2.0)
                pass_v2 = has_v2 and modcos >= 0.68 and n_mp >= 2 and (not fin_all or sp_plus_f >= max_known_sp - 1.0)
                pass_rg = has_rg and n_rt >= 1 and (not fin_top5 or sp_plus_f >= ref_sp_top5 + 1.5)
                passed = pass_v1 or pass_v2 or pass_rg

                tier_score = (
                    sp_plus_f
                    + (6.0 * modcos if (pass_v1 or pass_v2) else 0.0)
                    + 0.5 * (math.log1p(n_rt) - LOG2)
                    + (1.0 if n_src >= 2 else 0.0)
                )
                tier_score_all = (
                    sp_plus_f
                    + (6.0 * modcos if (has_v1 or has_v2) else 0.0)
                    + 0.5 * (math.log1p(n_rt) - LOG2)
                    + (1.0 if n_src >= 2 else 0.0)
                )

                rec_c = {
                    "dataset": ds,
                    "molecule_id": mid,
                    "key": gk,
                    "is_true": is_true,
                    "has_v1": has_v1,
                    "has_v2": has_v2,
                    "has_rg": has_rg,
                    "n_src": n_src,
                    "modcos": modcos,
                    "n_mp": n_mp,
                    "n_rt": n_rt,
                    "sp_plus_f": sp_plus_f,
                    "sp_minus_maxk": sp_plus_f - max_known_sp,
                    "sp_minus_top5": sp_plus_f - ref_sp_top5,
                    "passed": passed,
                    "tier_score": tier_score,
                    "tier_score_all": tier_score_all,
                    **sc,
                }
                all_scored.append(rec_c)
                if passed:
                    elig.append(rec_c)
                if is_true:
                    src_tags = []
                    if has_v1: src_tags.append("v1")
                    if has_v2: src_tags.append("v2")
                    if has_rg: src_tags.append("rg")
                    true_sources = "+".join(src_tags)
                    if passed:
                        pass_gate_true = True
                    else:
                        reasons = []
                        if has_v1:
                            if modcos < 0.65: reasons.append("v1_modcos")
                            if n_mp < 2: reasons.append("v1_nmp")
                            if fin_all and sp_plus_f < max_known_sp - 2.0: reasons.append("v1_sp")
                        if has_v2:
                            if modcos < 0.68: reasons.append("v2_modcos")
                            if n_mp < 2: reasons.append("v2_nmp")
                            if fin_all and sp_plus_f < max_known_sp - 1.0: reasons.append("v2_sp")
                        if has_rg:
                            if fin_top5 and sp_plus_f < ref_sp_top5 + 1.5: reasons.append("rg_sp")
                        reject_reason = "|".join(reasons)

            cand_records.extend(all_scored)

            # Ranks among all_scored and among elig
            all_sorted_tier = sorted(all_scored, key=lambda x: (-x["tier_score_all"], -x["sp_plus_f"], x["key"]))
            all_sorted_sp = sorted(all_scored, key=lambda x: (-x["sp_plus_f"], x["key"]))
            elig_sorted = sorted(elig, key=lambda x: (-x["tier_score"], -x["sp_plus_f"], x["key"]))

            rank_in_all_tier = next((i for i, x in enumerate(all_sorted_tier, 1) if x["is_true"]), 0)
            rank_in_all_sp = next((i for i, x in enumerate(all_sorted_sp, 1) if x["is_true"]), 0)
            rank_in_elig = next((i for i, x in enumerate(elig_sorted, 1) if x["is_true"]), 0)
            top2_elig = rank_in_elig in (1, 2)
            top1_elig = rank_in_elig == 1
            top2_all_tier = rank_in_all_tier in (1, 2)
            top2_all_sp = rank_in_all_sp in (1, 2)

            # Check actual placement rank in unified Cond B
            meta = mol_meta.get(mid, {})
            records.append({
                "dataset": ds,
                "molecule_id": mid,
                "is_np": ds != "gnps_timstof_stress",
                "is_enveda": ds == "enveda_natural_products",
                "n_mB": len(gen_list),
                "n_scored": len(all_scored),
                "n_elig": len(elig),
                "in_mB_true": in_mB_true,
                "in_scored_true": in_scored_true,
                "pass_gate_true": pass_gate_true,
                "top2_elig": top2_elig,
                "top1_elig": top1_elig,
                "top2_all_tier": top2_all_tier,
                "top2_all_sp": top2_all_sp,
                "rank_in_all_tier": rank_in_all_tier,
                "rank_in_all_sp": rank_in_all_sp,
                "rank_in_elig": rank_in_elig,
                "true_sources": true_sources,
                "reject_reason": reject_reason,
            })

    df = pd.DataFrame(records)
    cdf = pd.DataFrame(cand_records)

    print("\n=== FUNNEL ATTRITION TABLE (dev04, Condition B, noref) ===")
    for name, sub in [
        ("enveda_0_4", df[df["is_enveda"]]),
        ("np_0_4", df[df["is_np"]]),
        ("public_np", df[df["dataset"] == "public_natural_products"]),
        ("timsbench", df[df["dataset"] == "timsbench_plant_standards"]),
        ("gnps_0_4", df[df["dataset"] == "gnps_timstof_stress"]),
        ("dev_0_4 (ALL)", df),
    ]:
        n = len(sub)
        mB_hit = int(sub["in_mB_true"].sum())
        sc_hit = int(sub["in_scored_true"].sum())
        pg_hit = int(sub["pass_gate_true"].sum())
        t2_elig = int(sub["top2_elig"].sum())
        t1_elig = int(sub["top1_elig"].sum())
        t2_all_t = int(sub["top2_all_tier"].sum())
        t2_all_s = int(sub["top2_all_sp"].sum())
        print(
            f"{name:15s} N={n:4d} | mean_mB={sub['n_mB'].mean():.2f} mean_elig={sub['n_elig'].mean():.2f} | "
            f"in_mB={mB_hit:4d} ({mB_hit/n*100:5.1f}%) | "
            f"pass_gate={pg_hit:4d} ({pg_hit/n*100:5.1f}%) | "
            f"top2_elig={t2_elig:4d} ({t2_elig/n*100:5.1f}%) [top1={t1_elig:4d} ({t1_elig/n*100:5.1f}%)] | "
            f"top2_all_tier={t2_all_t:4d} ({t2_all_t/n*100:5.1f}%) | top2_all_sp={t2_all_s:4d} ({t2_all_s/n*100:5.1f}%)"
        )

    print("\n=== np_0_4: WHY TRUE ANSWERS IN mB WERE REJECTED BY ADMISSION GATE ===")
    np_df = df[df["is_np"]]
    rej = np_df[np_df["in_scored_true"] & (~np_df["pass_gate_true"])]
    print(f"Total np_0_4 true in mB: {int(np_df['in_scored_true'].sum())}, passed gate: {int(np_df['pass_gate_true'].sum())}, rejected by gate: {len(rej)}")
    print(rej.groupby(["true_sources", "reject_reason"]).size().sort_values(ascending=False).head(20))

    print("\n=== np_0_4: LOST IN INTRA-GENERATED RANKING (passed gate, but rank_in_elig > 2) ===")
    lost_rank = np_df[np_df["pass_gate_true"] & (~np_df["top2_elig"])]
    print(f"Passed gate but rank > 2: {len(lost_rank)}")
    print("Distribution of rank_in_elig among passed_gate:")
    print(np_df[np_df["pass_gate_true"]]["rank_in_elig"].value_counts().sort_index())

    print("\n=== np_0_4: DISTRIBUTION OF rank_in_all_tier AMONG ALL TRUE IN mB ===")
    print(np_df[np_df["in_scored_true"]]["rank_in_all_tier"].value_counts().sort_index())

    print("\n=== np_0_4: BREAKDOWN OF TRUE ANSWERS IN mB BY SOURCE ===")
    print(np_df[np_df["in_scored_true"]].groupby("true_sources")[["pass_gate_true", "top2_elig", "top2_all_tier", "top2_all_sp"]].agg(["count", "sum"]))

    # Save JSON summary
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_dev04": len(df),
        "n_np04": len(np_df),
        "n_enveda": int(df["is_enveda"].sum()),
        "np04_in_mB": int(np_df["in_scored_true"].sum()),
        "np04_pass_gate": int(np_df["pass_gate_true"].sum()),
        "np04_top2_elig": int(np_df["top2_elig"].sum()),
        "enveda_in_mB": int(df[df["is_enveda"]]["in_scored_true"].sum()),
        "enveda_pass_gate": int(df[df["is_enveda"]]["pass_gate_true"].sum()),
        "enveda_top2_elig": int(df[df["is_enveda"]]["top2_elig"].sum()),
    }
    (out_dir / "funnel_diagnostic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
