"""PG-06 Bucket 4 — Stage-1 / Stage-2 / Promotion Survival Curve on dev04 (`reach_v4_shift_p59`).

Quantifies exact Condition-B Top-1, Hit@25, MRR@25 (`G_mrr25`), Condition-A Harm (`H_mrr25`, `H_top1`),
and `Net@25%` across:
  1. Stage-1 shortlist width `k in {10, 20, 40, 60, 100}` (both on the `live` Stage-1/Stage-2 pool
     ranked by Stage-1 `FLARE v2 + ens4` pre-filter score, AND on `#59` `PredictedParentIndex`
     `mc >= 0.60` isolated fallback, alongside `bench_03_wider_caps.json` raw pool counts).
  2. Stage-2 `LocalIsomerSpecialist` within-pool rank distribution (`rank 1`, `top 2`, `top 5`,
     `top 10`, `>10`) and exact loss attribution between Stage-2 and Final Top-25.
  3. Promotion / admission threshold sweep (`tier1_prob`, `tier1_margin`, `tail_kmax`, `prob_threshold`)
     measuring exact Condition-B Top-1 / MRR@25 left on the table vs Condition-A `H_top1`.

Zero GPU, zero CASMI reads.
Outputs:
  - `pipeline/results/pregate_pg06_reach_funnel_oracle/bucket4_survival_curve.json`
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS
from pipeline.results.pregate_pg06_reach_funnel_oracle import common as C
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4_stage2_lao as P4


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rr25(rows: Sequence[dict[str, Any]], truth_keys: set[str]) -> tuple[float, int | None]:
    for idx, r in enumerate(rows[:25]):
        if str(r.get("key", "")) in truth_keys:
            return 1.0 / (idx + 1), idx + 1
    return 0.0, None


def _stage1_prefilter_order(nov: Sequence[dict[str, Any]]) -> np.ndarray:
    """Rank generated candidates by within-molecule standardized `0.55 * flare_v2 + 0.45 * rk_v`."""
    n = len(nov)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    fl = np.array([float(g.get("flare_v2", 0.0)) for g in nov], dtype=np.float64)
    rk = np.array([float(g.get("rk_v", 0.0)) for g in nov], dtype=np.float64)
    fl = np.where(np.isfinite(fl), fl, np.nanmedian(fl[np.isfinite(fl)]) if np.isfinite(fl).any() else 0.0)
    rk = np.where(np.isfinite(rk), rk, np.nanmedian(rk[np.isfinite(rk)]) if np.isfinite(rk).any() else 0.0)
    sf = float(np.std(fl))
    sr = float(np.std(rk))
    zf = (fl - float(np.mean(fl))) / (sf if sf > 1e-9 else 1.0)
    zr = (rk - float(np.mean(rk))) / (sr if sr > 1e-9 else 1.0)
    sc = 0.55 * zf + 0.45 * zr
    return np.argsort(-sc, kind="mergesort")


def evaluate_policy_and_k(
    items: Sequence[dict[str, Any]],
    pA_list: Sequence[np.ndarray],
    pB_list: Sequence[np.ndarray],
    truth: dict[str, set[str]],
    fold_ok: set[str],
    policy: LIR.SpecialistAdmissionPolicy,
    *,
    stage1_k: int | None = None,
) -> dict[str, Any]:
    """Evaluate Condition A & B metrics across dev04 slices for a given (policy, stage1_k)."""
    per_mol: list[dict[str, Any]] = []
    for it, pA, pB in zip(items, pA_list, pB_list):
        mid = str(it["molecule_id"])
        if mid not in fold_ok:
            continue
        ds = str(it["dataset"])
        tks = truth.get(mid, set())
        rows_A = it["rows_A"]
        rows_B = it["rows_B"]
        novA = it["novA"]
        novB = it["novB"]

        if stage1_k is not None:
            if len(novA) > stage1_k:
                ordA = _stage1_prefilter_order(novA)[:stage1_k]
                novA = [novA[int(i)] for i in ordA]
                pA = pA[ordA]
            if len(novB) > stage1_k:
                ordB = _stage1_prefilter_order(novB)[:stage1_k]
                novB = [novB[int(i)] for i in ordB]
                pB = pB[ordB]

        base_rrA, base_rkA = _rr25(rows_A, tks)
        mA = LIR.admit_specialist_candidates(rows_A, novA, pA, policy, top_k=25)
        mB = LIR.admit_specialist_candidates(rows_B, novB, pB, policy, top_k=25)

        rrA, rkA = _rr25(mA, tks)
        rrB, rkB = _rr25(mB, tks)

        gen_has_ans = any(str(g.get("key", "")) in tks for g in novB)
        n_gen_A = sum(1 for r in mA if bool(r.get("is_generated", False)))
        h_top1 = 1.0 if (base_rkA == 1 and rkA != 1) else 0.0

        per_mol.append({
            "molecule_id": mid,
            "dataset": ds,
            "gen_has_ans": gen_has_ans,
            "rrB": rrB,
            "hit25_B": 1.0 if rkB is not None else 0.0,
            "top1_B": 1.0 if rkB == 1 else 0.0,
            "top3_B": 1.0 if (rkB is not None and rkB <= 3) else 0.0,
            "h_mrr25": rrA - base_rrA,
            "h_top1": h_top1,
            "net25": 0.25 * rrB + 0.75 * (rrA - base_rrA),
            "n_gen_A": n_gen_A,
            "n_novB": len(novB),
        })

    df = pd.DataFrame(per_mol)
    out: dict[str, Any] = {}
    for sname, mask in (
        ("enveda_0_4", df["dataset"] == "enveda_natural_products"),
        ("timsbench", df["dataset"] == "timsbench_plant_standards"),
        ("public_np", df["dataset"] == "public_natural_products"),
        ("np_0_4", df["dataset"].isin(C.NP_DATASETS)),
        ("gnps_0_4", df["dataset"] == "gnps_timstof_stress"),
        ("dev_0_4", np.ones(len(df), dtype=bool)),
    ):
        sub = df[mask]
        if sub.empty:
            continue
        out[sname] = {
            "n": int(len(sub)),
            "stage1_hits_B": int(sub["gen_has_ans"].sum()),
            "stage1_recall_B": round(float(sub["gen_has_ans"].mean()), 4),
            "hit25_B": int(sub["hit25_B"].sum()),
            "hit25_rate_B": round(float(sub["hit25_B"].mean()), 4),
            "top1_B": int(sub["top1_B"].sum()),
            "top1_rate_B": round(float(sub["top1_B"].mean()), 4),
            "top3_B": int(sub["top3_B"].sum()),
            "G_mrr25": round(float(sub["rrB"].mean()), 4),
            "H_mrr25": round(float(sub["h_mrr25"].mean()), 4),
            "H_top1": round(float(sub["h_top1"].mean()), 4),
            "Net25": round(float(sub["net25"].mean()), 4),
            "mean_gen_A": round(float(sub["n_gen_A"].mean()), 3),
            "mean_novB_scored": round(float(sub["n_novB"].mean()), 2),
        }
    return out


def analyze_stage2_specialist_ranks(
    items: Sequence[dict[str, Any]],
    pB_list: Sequence[np.ndarray],
    truth: dict[str, set[str]],
    fold_ok: set[str],
    policy: LIR.SpecialistAdmissionPolicy,
) -> dict[str, Any]:
    """Within-generated-pool rank distribution & loss attribution for all generated Condition-B answers."""
    rows: list[dict[str, Any]] = []
    for it, pB in zip(items, pB_list):
        mid = str(it["molecule_id"])
        if mid not in fold_ok:
            continue
        ds = str(it["dataset"])
        tks = truth.get(mid, set())
        novB = it["novB"]
        if not novB:
            continue
        ans_indices = [i for i, g in enumerate(novB) if str(g.get("key", "")) in tks]
        if not ans_indices:
            continue

        # Rank within novB by specialist prob and by sp_plus_f
        probs = np.asarray(pB, dtype=np.float64)
        sps = np.array([float(g.get("sp_plus_f", -1e9)) for g in novB], dtype=np.float64)
        ord_prob = np.argsort(-probs, kind="mergesort")
        ord_sp = np.argsort(-sps, kind="mergesort")
        rank_prob = {int(i): r + 1 for r, i in enumerate(ord_prob)}
        rank_sp = {int(i): r + 1 for r, i in enumerate(ord_sp)}

        best_ai = min(ans_indices, key=lambda i: rank_prob[i])
        r_prob = rank_prob[best_ai]
        r_sp = rank_sp[best_ai]
        ans_prob = float(probs[best_ai])

        mB = LIR.admit_specialist_candidates(it["rows_B"], novB, probs, policy, top_k=25)
        _, final_rk = _rr25(mB, tks)
        prom_B = any(bool(r.get("promoted", False)) for r in it["rows_B"][:2])

        if final_rk == 1:
            fate = "admitted_rank1"
        elif final_rk is not None and final_rk <= 3:
            fate = "admitted_rank2_3"
        elif final_rk is not None and final_rk <= 25:
            fate = "admitted_rank4_25"
        elif prom_B:
            fate = "blocked_by_promoted_known"
        elif ans_prob < policy.tail_prob_threshold:
            fate = "dropped_below_prob_threshold"
        elif r_prob > (policy.tail_kmax or policy.kmax):
            fate = "dropped_by_specialist_kmax"
        else:
            fate = "dropped_by_known_sp_margin"

        rows.append({
            "molecule_id": mid,
            "dataset": ds,
            "pool_size": len(novB),
            "spec_rank": r_prob,
            "sp_rank": r_sp,
            "ans_prob": ans_prob,
            "final_rank": final_rk,
            "fate": fate,
        })

    df = pd.DataFrame(rows)
    out: dict[str, Any] = {}
    for sname, mask in (
        ("enveda_0_4", df["dataset"] == "enveda_natural_products"),
        ("timsbench", df["dataset"] == "timsbench_plant_standards"),
        ("public_np", df["dataset"] == "public_natural_products"),
        ("np_0_4", df["dataset"].isin(C.NP_DATASETS)),
        ("gnps_0_4", df["dataset"] == "gnps_timstof_stress"),
        ("dev_0_4", np.ones(len(df), dtype=bool)),
    ):
        sub = df[mask]
        if sub.empty:
            continue
        sr = sub["spec_rank"].to_numpy()
        spr = sub["sp_rank"].to_numpy()
        fates = sub["fate"].value_counts().to_dict()
        out[sname] = {
            "n_generated_answers": int(len(sub)),
            "specialist_rank1": int((sr == 1).sum()),
            "specialist_top2": int((sr <= 2).sum()),
            "specialist_top5": int((sr <= 5).sum()),
            "specialist_top10": int((sr <= 10).sum()),
            "specialist_gt10": int((sr > 10).sum()),
            "specialist_rank1_rate": round(float((sr == 1).mean()), 4),
            "specialist_top5_rate": round(float((sr <= 5).mean()), 4),
            "specialist_median_rank": round(float(np.median(sr)), 2),
            "sp_only_rank1": int((spr == 1).sum()),
            "sp_only_top5": int((spr <= 5).sum()),
            "fate_breakdown": {str(k): int(v) for k, v in fates.items()},
        }
    return out


def sweep_p59_k_on_np04(
    items: Sequence[dict[str, Any]],
    pB_list: Sequence[np.ndarray],
    truth: dict[str, set[str]],
    fold_ok: set[str],
) -> dict[str, Any]:
    """Sweep k in {20, 40, 60, 100} for #59 PredictedParentIndex (mc >= 0.60, !promoted & n_live < 2)
    on NP_DATASETS to quantify exact Stage-1 recall left on the table by #59 k=20 truncation."""
    _log("Sweeping #59 PredictedParentIndex k in {20, 40, 60, 100} on np_0_4 isolated fallback (!promoted & n_live < 2)...")
    cdir = DC.resolve_cube_dir()
    cand_df = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["molecule_id", "formula_key", "formula_llr_fix3", "is_answer"],
    ).to_pandas()
    cand_df["molecule_id"] = cand_df["molecule_id"].astype(str)
    top2_B: dict[str, list[int]] = {}
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        gb = g[~g["is_answer"].astype(bool)]
        src = gb if not gb.empty else g
        top2_B[str(mid)] = [int(x) for x in src.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False).index[:2]]

    # Identify isolated-fallback queries (!promoted & n_live < 2) in Condition B
    fb_by_ds: dict[str, list[str]] = {ds: [] for ds in C.NP_DATASETS}
    live_keys_B: dict[str, set[str]] = {}
    for it, pB in zip(items, pB_list):
        mid = str(it["molecule_id"])
        ds = str(it["dataset"])
        if mid not in fold_ok or ds not in fb_by_ds:
            continue
        mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], pB, P4.REACH_V4_POLICY, top_k=25)
        prom_B = any(bool(r.get("promoted", False)) for r in mB)
        n_adm_B = sum(1 for r in mB if bool(r.get("is_generated", False)))
        live_keys_B[mid] = {str(g["key"]) for g in it["novB"]}
        if (not prom_B) and (n_adm_B < 2):
            fb_by_ds[ds].append(mid)

    pidx = PPI.PredictedParentIndex(C.COCONUT_PARENTS_PQ, polarities=("pos", "neg"))
    ks = (20, 40, 60, 100)
    out: dict[str, Any] = {}
    agg = {k: {"n_fb_mols": 0, "disjoint_hits_B": 0, "total_cands": 0} for k in ks}
    agg["uncapped"] = {"n_fb_mols": 0, "disjoint_hits_B": 0, "total_cands": 0}

    for ds in C.NP_DATASETS:
        C.ensure_non_casmi(ds)
        mids = sorted(fb_by_ds[ds])
        eval_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        flat_spec = VNS.load_flat_spectra(eval_dir / "spectra" / "spectra.parquet", mids)
        excl_map = {m: set(truth.get(m, set())) for m in mids}
        parents_by_mol, _ = PPI.find_predicted_grounded_parents(
            mids, {m: top2_B.get(m, []) for m in mids}, flat_spec, pidx,
            excluded_parent_keys_by_mol=excl_map,
            max_parents_per_mol=12, min_modcos=0.60, min_matched_peaks=4,
        )
        cands_by_mol, _ = PPI.generate_predicted_parent_candidates(
            parents_by_mol, idx=None, existing_live_keys_by_mol=live_keys_B,
            max_virtual_per_mol=200, max_products_per_parent=12,
        )
        ds_res: dict[str, Any] = {}
        for k in (*ks, None):
            klabel = f"k_{k}" if k is not None else "uncapped"
            hits = 0
            tot_c = 0
            for m in mids:
                tks = truth.get(m, set())
                cands = cands_by_mol.get(m, [])
                if k is not None:
                    cands = cands[:k]
                tot_c += len(cands)
                if any(str(c["key"]) in tks for c in cands):
                    hits += 1
            ds_res[klabel] = {"n_fb_mols": len(mids), "disjoint_hits_B": hits, "total_cands": tot_c}
            ak = k if k is not None else "uncapped"
            agg[ak]["n_fb_mols"] += len(mids)
            agg[ak]["disjoint_hits_B"] += hits
            agg[ak]["total_cands"] += tot_c
        out[ds] = ds_res

    out["np_0_4"] = {
        (f"k_{k}" if isinstance(k, int) else k): v for k, v in agg.items()
    }
    return out


def main() -> None:
    t0 = time.time()
    _log("=== PG-06 Bucket 4: Stage-1 / Stage-2 / Promotion Survival Curve ===")

    e180 = R51A._load_e180()
    st = P2.load_static(C.SCORE_CACHE)
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    truth = J._load_truth_keys(list(C.ALL_DEV_DATASETS), base=base)

    items_nr = R51A._filter_items_e180(P2.build_items(st, "live", "noref", LIR.FEATURE_SCHEMA_V1), e180)
    _, pA_nr, pB_nr = P4.fit_oof_v1_models(items_nr)

    # 1. Stage-1 k truncation sweep on live pool
    _log("Running Stage-1 shortlist width k in {10, 20, 40, 60, 100} sweep on dev04 live pool...")
    k_sweep: dict[str, Any] = {}
    for k in (10, 20, 40, 60, 100):
        k_sweep[f"k_{k}"] = evaluate_policy_and_k(items_nr, pA_nr, pB_nr, truth, fold_ok, P4.REACH_V4_POLICY, stage1_k=k)

    # 2. Stage-2 LocalIsomerSpecialist rank & fate breakdown
    _log("Analyzing Stage-2 LocalIsomerSpecialist within-pool rank & loss attribution...")
    spec_ranks = analyze_stage2_specialist_ranks(items_nr, pB_nr, truth, fold_ok, P4.REACH_V4_POLICY)

    # 3. Promotion / admission threshold sweep
    _log("Running Promotion / Admission threshold sweep...")
    base_pol = P4.REACH_V4_POLICY
    pol_grid = {
        "shipped_reach_v4": base_pol,
        "no_tier1": replace(base_pol, tier1_prob=None),
        "tier1_p90_m20": replace(base_pol, tier1_prob=0.90, tier1_margin=2.0, tier2_prob=0.85),
        "tier1_p80_m15": replace(base_pol, tier1_prob=0.80, tier1_margin=1.5, tier2_prob=0.75, tier3_prob=0.65),
        "tier1_p70_m10": replace(base_pol, tier1_prob=0.70, tier1_margin=1.0, tier2_prob=0.65, tier3_prob=0.55),
        "tier1_p80_single_parent": replace(base_pol, tier1_prob=0.80, tier1_margin=1.5, tier2_prob=0.75, tier3_prob=0.65, tier1_require_multi_parent=False),
        "tail_kmax6_p02": replace(base_pol, tail_kmax=6, tail_prob_threshold=0.02),
        "prob_p08_p08": replace(base_pol, prob_threshold_slot1=0.08, prob_threshold_slot2=0.08),
    }
    policy_sweep: dict[str, Any] = {}
    for pname, pol in pol_grid.items():
        policy_sweep[pname] = evaluate_policy_and_k(items_nr, pA_nr, pB_nr, truth, fold_ok, pol, stage1_k=None)

    # 4. #59 PredictedParentIndex k sweep on np_0_4 isolated fallback
    p59_k_sweep = sweep_p59_k_on_np04(items_nr, pB_nr, truth, fold_ok)

    # 5. Also load bench_03_wider_caps.json for raw Stage-1 (10/6/10 -> 25/15/25 -> 30/20/30 -> uncapped) reference
    b03_path = ROOT / "pipeline/results/track2_w12_reach_v4_unlocked/bench_03_wider_caps.json"
    bench03_ref = json.loads(b03_path.read_text(encoding="utf-8")) if b03_path.is_file() else {}

    report = {
        "bucket": "bucket4_survival_curve",
        "casmi_files_read": 0,
        "stage1_k_sweep_live": k_sweep,
        "stage2_specialist_rank_and_fate": spec_ranks,
        "promotion_policy_sweep": policy_sweep,
        "p59_isolated_fb_k_sweep_np04": p59_k_sweep,
        "bench03_wider_caps_ref": bench03_ref.get("wider_stage2_caps", {}),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json = C.RES_DIR / "bucket4_survival_curve.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    for kl in ("k_10", "k_20", "k_40", "k_60", "k_100"):
        ev = k_sweep[kl]["enveda_0_4"]
        np4 = k_sweep[kl]["np_0_4"]
        _log(
            f"  live {kl:5s} | enveda: s1={ev['stage1_hits_B']}/168, hit25={ev['hit25_B']}, top1={ev['top1_B']}, G={ev['G_mrr25']}, Net25={ev['Net25']} "
            f"| np04: s1={np4['stage1_hits_B']}/1029, hit25={np4['hit25_B']}, top1={np4['top1_B']}, G={np4['G_mrr25']}, Net25={np4['Net25']}"
        )
    _log(f"  p59 fb np_0_4 k-sweep: {p59_k_sweep['np_0_4']}")


if __name__ == "__main__":
    main()
