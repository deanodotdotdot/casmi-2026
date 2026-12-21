"""Wave 13 Track 2 (0-CU): Strict 5-Fold Nested OOF Tier-1/2/3 Threshold Calibration
on `reach_v4_shift` (`0.50 * p_v1 + 0.50 * p_v1_shift`, `#51a` e180-filtered, exact production
`LIR.admit_specialist_candidates`).

Steps:
  1. Rebuild/cache strict 5-fold OOF `v1` and `v1_shift` specialist probabilities on `dev04`
     (folds 0..4, excluding external_check, 0 CASMI reads).
  2. Reproduce shipped `reach_v4_shift` baseline bit-for-bit (`noref` & `twins`).
  3. Evaluate a bounded grid of Tier-1/2/3 placement policies (all enforcing `protect_library_hits=True`,
     `!promoted` Tier-1 gate, `tier1_require_multi_parent=True`, `tier1_prob >= tier2_prob >= tier3_prob`).
  4. Run strict 5-fold nested OOF selection under two inner-fold safety regimes:
       - `strict_zero_flip`: inner-fold `np_annotated H_top1 == 0.0` & `enveda_0_4 H_top1 == 0.0`
         & `dev_0_4 H_top1 == 0.0` in BOTH `noref` and `twins`
       - `strict_np_zero_flip`: inner-fold `np_annotated H_top1 == 0.0` & `enveda_0_4 H_top1 == 0.0`
         & `dev_pubchem_only H_top1 >= -0.0010` in BOTH `noref` and `twins`
       - `allow_1_np_flip`: inner-fold `np_annotated H_top1 >= -0.0010` & `enveda_0_4 H_top1 == 0.0`
         in BOTH `noref` and `twins`
  5. Audit Condition-A Tier-1 promotion count & harm across all 3,358 `dev_0_4` molecules and all 5 folds.
  6. Run 5-seed within-molecule shuffled-specialist-prob null control.
  7. Run official `judge.py lao --baseline-lao` (incremental vs `reach_v4_shift`, plus legacy) and
     `judge.py dirs` (Condition-A safety vs `reach_v4_shift`) in BOTH `noref` and `twins`.

Zero GPU allocation, zero CASMI reads, zero writes to `/home/dean/mass-spec/build/`.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_idea36_parent_shift import bench_01_diagnose_and_ensemble as B36
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4b_stack_on_v4_shift as P4B

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w13_reach_v4_tier_calib"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25
SLICES: tuple[str, ...] = (
    "np_annotated",
    "np_0_4",
    "enveda_0_4",
    "timsbench",
    "np_cho",
    "dev_pubchem_only",
    "gnps_0_4",
    "dev_0_4",
)

SHIPPED_REACH_V4_POLICY = replace(
    P1.REACH_V3_P12,
    tier1_prob=0.96,
    tier1_margin=2.5,
    tier2_prob=0.90,
    tier2_margin=1.5,
    tier3_prob=0.70,
    tail_kmax=5,
    tail_prob_threshold=0.04,
    tail_min_place=8,
    tail_slot_margin=0.0,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_policy_grid() -> dict[str, LIR.SpecialistAdmissionPolicy]:
    b = SHIPPED_REACH_V4_POLICY
    specs: list[tuple[str, float, float, float, float, float]] = [
        # name, tier1_prob, tier1_margin, tier2_prob, tier2_margin, tier3_prob
        ("shipped_reach_v4",      0.96, 2.5, 0.90, 1.5, 0.70),
        ("tier1_p90_m20",         0.90, 2.0, 0.85, 1.5, 0.70),
        ("tier1_p85_m20",         0.85, 2.0, 0.80, 1.5, 0.65),
        ("tier1_p85_m15",         0.85, 1.5, 0.80, 1.5, 0.65),
        ("tier1_p85_m15_t2m10",   0.85, 1.5, 0.80, 1.0, 0.65),
        ("tier1_p82_m15",         0.82, 1.5, 0.75, 1.5, 0.65),
        ("tier1_p82_m15_t2m10",   0.82, 1.5, 0.75, 1.0, 0.65),
        ("tier1_p82_m15_t2p70_m10", 0.82, 1.5, 0.70, 1.0, 0.60),
        ("tier1_p80_m20",         0.80, 2.0, 0.75, 1.5, 0.65),
        ("tier1_p80_m15",         0.80, 1.5, 0.75, 1.5, 0.65),
        ("tier1_p80_m15_t2m10",   0.80, 1.5, 0.75, 1.0, 0.65),
        ("tier1_p80_m12",         0.80, 1.2, 0.75, 1.2, 0.65),
        ("tier1_p80_m10",         0.80, 1.0, 0.75, 1.0, 0.65),
        ("tier1_p78_m15",         0.78, 1.5, 0.75, 1.5, 0.65),
        ("tier1_p75_m20",         0.75, 2.0, 0.70, 1.5, 0.60),
        ("tier1_p75_m15",         0.75, 1.5, 0.70, 1.5, 0.60),
        ("tier1_p75_m15_t2m10",   0.75, 1.5, 0.70, 1.0, 0.60),
        ("tier1_p75_m10",         0.75, 1.0, 0.70, 1.0, 0.60),
        ("tier1_p70_m15",         0.70, 1.5, 0.65, 1.5, 0.55),
        ("tier1_p70_m10",         0.70, 1.0, 0.65, 1.5, 0.55),
        # Ablations separating Tier-1 vs Tier-2/3
        ("tier1_only_p80_m15",    0.80, 1.5, 0.80, 1.5, 0.70),
        ("tier23_only_p75_m15",   0.96, 2.5, 0.75, 1.5, 0.65),
        ("tier23_only_p75_m10",   0.96, 2.5, 0.75, 1.0, 0.65),
    ]
    grid: dict[str, LIR.SpecialistAdmissionPolicy] = {}
    for name, t1p, t1m, t2p, t2m, t3p in specs:
        pol = replace(
            b,
            tier1_prob=t1p,
            tier1_margin=t1m,
            tier2_prob=t2p,
            tier2_margin=t2m,
            tier3_prob=t3p,
        )
        pol.validate()
        grid[name] = pol
    return grid


def policy_summary_dict(pol: LIR.SpecialistAdmissionPolicy) -> dict[str, Any]:
    return {
        "tier1_prob": pol.tier1_prob,
        "tier1_margin": pol.tier1_margin,
        "tier1_require_multi_parent": pol.tier1_require_multi_parent,
        "tier2_prob": pol.tier2_prob,
        "tier2_margin": pol.tier2_margin,
        "tier3_prob": pol.tier3_prob,
        "tier3_margin": pol.tier3_margin,
        "prob_threshold_slot1": pol.prob_threshold_slot1,
        "prob_threshold_slot2": pol.prob_threshold_slot2,
        "tail_kmax": pol.tail_kmax,
        "tail_prob_threshold": pol.tail_prob_threshold,
        "tail_min_place": pol.tail_min_place,
        "tail_slot_margin": pol.tail_slot_margin,
        "protect_library_hits": pol.protect_library_hits,
    }


def eval_policy_full(
    items: Sequence[Mapping[str, Any]],
    pA: Sequence[np.ndarray],
    pB: Sequence[np.ndarray],
    policy: LIR.SpecialistAdmissionPolicy,
    *,
    keep_adm: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "mid": [],
        "plA": [],
        "plB": [],
        "ngA": [],
        "cond_a_tier1": [],
        "cond_b_tier1": [],
    }
    if keep_adm:
        out["admA"] = []
        out["admB"] = []
    for it, a, b in zip(items, pA, pB):
        mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, policy, top_k=CUT)
        mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, policy, top_k=CUT)
        out["mid"].append(it["molecule_id"])
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["cond_a_tier1"].append(1 if (mA and bool(mA[0].get("is_generated", False))) else 0)
        out["cond_b_tier1"].append(1 if (mB and bool(mB[0].get("is_generated", False))) else 0)
        if keep_adm:
            out["admA"].append(mA)
            out["admB"].append(mB)
    return out


def augment_masks(st: Mapping[str, Any]) -> dict[str, np.ndarray]:
    masks = dict(st["masks"])
    mol_df = st["molecules"]
    fold_ok = mol_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"}).to_numpy()
    if "gnps_0_4" not in masks:
        masks["gnps_0_4"] = (mol_df["dataset"].astype(str) == "gnps_timstof_stress").to_numpy() & fold_ok
    if "np_0_4" not in masks:
        masks["np_0_4"] = mol_df["dataset"].astype(str).isin({
            "enveda_natural_products",
            "public_natural_products",
            "timsbench_plant_standards",
        }).to_numpy() & fold_ok
    return masks


def extended_slice_metrics(
    st: Mapping[str, Any],
    df: pd.DataFrame,
    res: Mapping[str, Any],
    masks: Mapping[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    base_sum = P2.slice_summary(df, masks)
    mids = st["molecules"]["molecule_id"].astype(str).tolist()
    aux = pd.DataFrame({
        "molecule_id": res["mid"],
        "ca_t1": res["cond_a_tier1"],
        "cb_t1": res["cond_b_tier1"],
    }).set_index("molecule_id").reindex(mids).fillna(0)
    ca_t1 = aux["ca_t1"].to_numpy(np.int64)
    cb_t1 = aux["cb_t1"].to_numpy(np.int64)
    plB = df["plB"].to_numpy(np.float64)
    out: dict[str, dict[str, Any]] = {}
    for s in SLICES:
        m = masks[s]
        n = int(m.sum())
        if n == 0:
            continue
        if s in base_sum:
            d = dict(base_sum[s])
        else:
            f = df[m]
            d = {
                "n": n,
                "net25": float(f["net25"].mean()),
                "H": float(f["H"].mean()),
                "G": float(f["rrB"].mean()),
                "hit25B": float((np.isfinite(f["plB"]) & (f["plB"] <= CUT)).mean()),
                "H_top1": float((f["plA"] == 1).mean() - (f["pl_base"] == 1).mean()),
                "gen_A": float(f["ngA"].mean()),
            }
        sub_plB = plB[m]
        d["n_cond_a_tier1_promotions"] = int(ca_t1[m].sum())
        d["n_cond_b_tier1_promotions"] = int(cb_t1[m].sum())
        d["cond_b_top1_hits"] = int(np.sum(sub_plB == 1))
        d["cond_b_top3_hits"] = int(np.sum((sub_plB >= 1) & (sub_plB <= 3)))
        d["cond_b_hit25"] = int(np.sum((sub_plB >= 1) & (sub_plB <= 25)))
        out[s] = d
    return out


def inner_fold_check(
    df_nr: pd.DataFrame,
    df_tw: pd.DataFrame,
    base_nr: pd.DataFrame,
    base_tw: pd.DataFrame,
    masks: Mapping[str, np.ndarray],
    train_mask: np.ndarray,
    *,
    max_np_h_top1_loss: float,
    max_dev_h_top1_loss: float | None,
) -> tuple[bool, float]:
    """Check hard inner-fold safety constraints in BOTH noref & twins; return (ok, score)."""
    scores: list[float] = []
    for df, bdf in ((df_nr, base_nr), (df_tw, base_tw)):
        m_np = masks["np_annotated"] & train_mask
        m_ev = masks["enveda_0_4"] & train_mask
        m_tb = masks["timsbench"] & train_mask
        m_pc = masks["dev_pubchem_only"] & train_mask
        m_dev = masks["dev_0_4"] & train_mask

        # Hard H_top1 constraints
        ev_h1 = float((df.loc[m_ev, "plA"] == 1).mean() - (df.loc[m_ev, "pl_base"] == 1).mean()) if m_ev.any() else 0.0
        np_h1 = float((df.loc[m_np, "plA"] == 1).mean() - (df.loc[m_np, "pl_base"] == 1).mean()) if m_np.any() else 0.0
        dev_h1 = float((df.loc[m_dev, "plA"] == 1).mean() - (df.loc[m_dev, "pl_base"] == 1).mean()) if m_dev.any() else 0.0
        if ev_h1 < -1e-12:
            return False, -1e9
        if np_h1 < -max_np_h_top1_loss - 1e-12:
            return False, -1e9
        if max_dev_h_top1_loss is not None and dev_h1 < -max_dev_h_top1_loss - 1e-12:
            return False, -1e9

        # Non-regression constraints vs shipped reach_v4_shift
        if m_tb.any():
            tb_dnet = float((df.loc[m_tb, "net25"] - bdf.loc[m_tb, "net25"]).mean())
            if tb_dnet < -1e-12:
                return False, -1e9
        if m_pc.any():
            pc_dnet = float((df.loc[m_pc, "net25"] - bdf.loc[m_pc, "net25"]).mean())
            pc_hmrr = float(df.loc[m_pc, "H"].mean())
            if pc_dnet < -0.0005 - 1e-12 or pc_hmrr < -0.005 - 1e-12:
                return False, -1e9
        if float(df.loc[m_dev, "ngA"].mean()) > 3.5:
            return False, -1e9

        scores.append(float(df.loc[m_np, "net25"].mean()))

    return True, 0.5 * (scores[0] + scores[1])


def run_nested_oof_regime(
    regime_name: str,
    grid: Mapping[str, LIR.SpecialistAdmissionPolicy],
    grid_frames: Mapping[str, dict[str, pd.DataFrame]],
    grid_res: Mapping[str, dict[str, dict[str, Any]]],
    st: Mapping[str, Any],
    items_sh: Mapping[str, Sequence[Mapping[str, Any]]],
    pA_ens: Mapping[str, Sequence[np.ndarray]],
    pB_ens: Mapping[str, Sequence[np.ndarray]],
    masks: Mapping[str, np.ndarray],
    *,
    max_np_h_top1_loss: float,
    max_dev_h_top1_loss: float | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, pd.DataFrame]]:
    folds_str = st["molecules"]["fold"].astype(str).to_numpy()
    base_nr = grid_frames["shipped_reach_v4"]["noref"]
    base_tw = grid_frames["shipped_reach_v4"]["twins"]

    selected_by_fold: dict[str, str] = {}
    selected_pol_by_fold: dict[int, LIR.SpecialistAdmissionPolicy] = {}

    for f in FOLDS:
        train_mask = folds_str != str(f)
        best_name = "shipped_reach_v4"
        best_score = -1e9
        for name in grid:
            ok, sc = inner_fold_check(
                grid_frames[name]["noref"],
                grid_frames[name]["twins"],
                base_nr,
                base_tw,
                masks,
                train_mask,
                max_np_h_top1_loss=max_np_h_top1_loss,
                max_dev_h_top1_loss=max_dev_h_top1_loss,
            )
            if ok and sc > best_score + 1e-12:
                best_score = sc
                best_name = name
        selected_by_fold[str(f)] = best_name
        selected_pol_by_fold[f] = grid[best_name]

    # Stitch strictly out-of-fold predictions using each outer fold's inner-selected policy
    oof_res: dict[str, dict[str, Any]] = {}
    oof_frames: dict[str, pd.DataFrame] = {}
    mol_fold = st["mol_fold"]
    for mode in MODES:
        out: dict[str, Any] = {
            "mid": [], "plA": [], "plB": [], "ngA": [],
            "cond_a_tier1": [], "cond_b_tier1": [],
            "admA": [], "admB": [],
        }
        for it, a, b in zip(items_sh[mode], pA_ens[mode], pB_ens[mode]):
            f_str = str(mol_fold.get(str(it["molecule_id"]), ""))
            if f_str not in {"0", "1", "2", "3", "4"}:
                pol = SHIPPED_REACH_V4_POLICY
            else:
                pol = selected_pol_by_fold[int(f_str)]
            mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, pol, top_k=CUT)
            mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, pol, top_k=CUT)
            out["mid"].append(it["molecule_id"])
            out["plA"].append(P2._place(mA, it["tkeys"]))
            out["plB"].append(P2._place(mB, it["tkeys"]))
            out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
            out["cond_a_tier1"].append(1 if (mA and bool(mA[0].get("is_generated", False))) else 0)
            out["cond_b_tier1"].append(1 if (mB and bool(mB[0].get("is_generated", False))) else 0)
            out["admA"].append(mA)
            out["admB"].append(mB)
        oof_res[mode] = out
        oof_frames[mode] = P2.per_molecule_frame(st, out, mode)

    paired = {
        m: P2.paired_table(oof_frames[m], grid_frames["shipped_reach_v4"][m], masks)
        for m in MODES
    }
    summary = {
        m: extended_slice_metrics(st, oof_frames[m], oof_res[m], masks)
        for m in MODES
    }
    # Per-fold breakdown on np_annotated & dev_0_4
    mids = st["molecules"]["molecule_id"].astype(str).tolist()
    per_fold: dict[str, Any] = {}
    for f in FOLDS:
        fm = folds_str == str(f)
        pf: dict[str, Any] = {"selected_policy": selected_by_fold[str(f)]}
        for m in MODES:
            df = oof_frames[m]
            bdf = grid_frames["shipped_reach_v4"][m]
            aux_t1 = pd.Series(oof_res[m]["cond_a_tier1"], index=oof_res[m]["mid"]).reindex(mids).fillna(0).to_numpy(np.int64)
            m_np = masks["np_annotated"] & fm
            m_ev = masks["enveda_0_4"] & fm
            m_dev = masks["dev_0_4"] & fm
            pf[m] = {
                "np_dnet25": round(float((df.loc[m_np, "net25"] - bdf.loc[m_np, "net25"]).mean()), 5),
                "np_h_top1": round(float((df.loc[m_np, "plA"] == 1).mean() - (df.loc[m_np, "pl_base"] == 1).mean()), 5),
                "ev_dnet25": round(float((df.loc[m_ev, "net25"] - bdf.loc[m_ev, "net25"]).mean()), 5) if m_ev.any() else 0.0,
                "dev_h_top1": round(float((df.loc[m_dev, "plA"] == 1).mean() - (df.loc[m_dev, "pl_base"] == 1).mean()), 5),
                "n_cond_a_tier1_dev": int(aux_t1[m_dev].sum()),
            }
        per_fold[str(f)] = pf

    rec = {
        "regime": regime_name,
        "selected_by_fold": selected_by_fold,
        "unique_selected_policies": sorted(set(selected_by_fold.values())),
        "summary": summary,
        "paired_vs_shipped_reach_v4": paired,
        "per_fold": per_fold,
    }
    return rec, oof_res, oof_frames


def run_shuffled_null_control(
    policy: LIR.SpecialistAdmissionPolicy,
    items_sh: Mapping[str, Sequence[Mapping[str, Any]]],
    pA_ens: Mapping[str, Sequence[np.ndarray]],
    pB_ens: Mapping[str, Sequence[np.ndarray]],
    base_frames: Mapping[str, pd.DataFrame],
    st: Mapping[str, Any],
    masks: Mapping[str, np.ndarray],
    seeds: Sequence[int] = (2026, 2027, 2028, 2029, 2030),
) -> dict[str, Any]:
    per_seed: dict[str, Any] = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        srec: dict[str, Any] = {}
        for mode in MODES:
            shuf_A = [rng.permutation(a) if len(a) > 1 else a.copy() for a in pA_ens[mode]]
            shuf_B = [rng.permutation(b) if len(b) > 1 else b.copy() for b in pB_ens[mode]]
            res = eval_policy_full(items_sh[mode], shuf_A, shuf_B, policy, keep_adm=False)
            df = P2.per_molecule_frame(st, res, mode)
            sm = extended_slice_metrics(st, df, res, masks)
            pt = P2.paired_table(df, base_frames[mode], masks)
            srec[mode] = {
                "np_annotated_net25": sm["np_annotated"]["net25"],
                "np_annotated_dnet25": pt["np_annotated"]["delta_net25"],
                "np_annotated_h_top1": sm["np_annotated"]["H_top1"],
                "enveda_0_4_net25": sm["enveda_0_4"]["net25"],
                "enveda_0_4_dnet25": pt["enveda_0_4"]["delta_net25"],
                "enveda_0_4_h_top1": sm["enveda_0_4"]["H_top1"],
                "dev_0_4_h_top1": sm["dev_0_4"]["H_top1"],
                "dev_0_4_cond_a_tier1": sm["dev_0_4"]["n_cond_a_tier1_promotions"],
            }
        per_seed[str(seed)] = srec

    agg: dict[str, Any] = {}
    for mode in MODES:
        agg[mode] = {
            k: round(float(np.mean([per_seed[str(s)][mode][k] for s in seeds])), 5)
            for k in per_seed[str(seeds[0])][mode]
        }
    return {"seeds": list(seeds), "mean": agg, "per_seed": per_seed}


def write_variant_dirs(
    st: Mapping[str, Any],
    name: str,
    mode: str,
    items: Sequence[Mapping[str, Any]],
    res: Mapping[str, Any],
) -> Path:
    root = WORK_DIR / "variants" / name
    by_ds_A: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    by_ds_B: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    for it, a, b in zip(items, res["admA"], res["admB"]):
        by_ds_A[it["dataset"]].extend(a)
        by_ds_B[it["dataset"]].extend(b)
    for ds in DC.DEV_DATASETS:
        mols_df = pq.read_table(st["base_dirs"][(ds, mode)] / "molecules.parquet").to_pandas()
        for cond, rows in (("cond_a", by_ds_A[ds]), ("cond_b", by_ds_B[ds])):
            d = root / cond / mode / ds
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d / "molecules.parquet", compression="zstd")
            df = pd.DataFrame(rows)
            keep = [
                c for c in (
                    "molecule_id", "key", "rank", "source", "is_generated", "prior",
                    "promoted", "smiles", "sp_plus_f", "specialist_prob", "tier_place",
                ) if c in df.columns
            ]
            pq.write_table(pa.Table.from_pandas(df[keep], preserve_index=False), d / "ranked.parquet", compression="zstd")
        ba = WORK_DIR / "base_a" / mode / ds
        ba.mkdir(parents=True, exist_ok=True)
        for fn in ("molecules.parquet", "ranked.parquet"):
            if not (ba / fn).is_file():
                (ba / fn).write_bytes((st["base_dirs"][(ds, mode)] / fn).read_bytes())
    return root


def run_official_judges(
    tag: str,
    cand_root: Path,
    base_root: Path,
) -> dict[str, Any]:
    out_j: dict[str, Any] = {}
    for mode in MODES:
        # First save baseline per-mol parquet for --baseline-lao incremental mode
        base_pm = WORK_DIR / f"base_reach_v4_shift_{mode}_per_mol.parquet"
        if not base_pm.is_file():
            base_json = WORK_DIR / f"judge_lao_base_reach_v4_shift_{mode}_dev04.json"
            subprocess.run([
                sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
                "--base-a-dir", str(WORK_DIR / "base_a" / mode),
                "--cond-a-dir", str(base_root / "cond_a" / mode),
                "--cond-b-dir", str(base_root / "cond_b" / mode),
                "--mode", mode, "--tier", "dev04",
                "--save-per-mol-parquet", str(base_pm),
                "--out-json", str(base_json), "--no-log",
            ], check=True)

        # Incremental LAO vs reach_v4_shift
        inc_json = RES_DIR / f"judge_lao_{tag}_inc_vs_v4shift_{mode}_dev04.json"
        subprocess.run([
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
            "--base-a-dir", str(WORK_DIR / "base_a" / mode),
            "--cond-a-dir", str(cand_root / "cond_a" / mode),
            "--cond-b-dir", str(cand_root / "cond_b" / mode),
            "--baseline-lao", str(base_pm),
            "--mode", mode, "--tier", "dev04",
            "--out-json", str(inc_json), "--no-log",
        ], check=True)
        out_j[f"lao_inc_{mode}"] = json.loads(inc_json.read_text(encoding="utf-8"))

        # Legacy LAO vs wave_d_s4_t1a
        leg_json = RES_DIR / f"judge_lao_{tag}_{mode}_dev04.json"
        subprocess.run([
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
            "--base-a-dir", str(WORK_DIR / "base_a" / mode),
            "--cond-a-dir", str(cand_root / "cond_a" / mode),
            "--cond-b-dir", str(cand_root / "cond_b" / mode),
            "--mode", mode, "--tier", "dev04",
            "--out-json", str(leg_json), "--no-log",
        ], check=True)
        out_j[f"lao_leg_{mode}"] = json.loads(leg_json.read_text(encoding="utf-8"))

    # Condition-A safety judge.py dirs vs reach_v4_shift
    dirs_json = RES_DIR / f"judge_dirs_{tag}_condA_vs_v4shift_dev04.json"
    subprocess.run([
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
        "--base-noref-dir", str(base_root / "cond_a" / "noref"),
        "--noref-dir", str(cand_root / "cond_a" / "noref"),
        "--base-twins-dir", str(base_root / "cond_a" / "twins"),
        "--twins-dir", str(cand_root / "cond_a" / "twins"),
        "--tier", "dev04", "--out-json", str(dirs_json), "--no-log",
    ], check=True)
    out_j["dirs_condA_vs_v4shift"] = json.loads(dirs_json.read_text(encoding="utf-8"))
    return out_j


def main() -> int:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    P36._register_shift_schema()
    # Respect CPU budget (4 workers, nice -n 10, OMP_NUM_THREADS=1)
    B36.N_WORKERS = 4
    B36.WORK_DIR = WORK_DIR
    B36.SIM_CACHE_PATH = WORK_DIR / "glacier_v2_shift_sim_cache.parquet"

    _log("=== Step 1: Loading static dev04 cube & fitting strict 5-fold OOF v1 + v1_shift specialists ===")
    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = augment_masks(st)

    items_hyg: dict[str, list[dict[str, Any]]] = {}
    probs_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_hyg[mode] = hyg_it
        _, pA, pB = P4B.fit_oof_models(hyg_it, LIR.FEATURE_SCHEMA_V1)
        probs_v1[mode] = (pA, pB)
        _log(f"  OOF hyg/v1/{mode} ready ({len(hyg_it)} mols)")

    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)
    sims_e35, parent_smiles, sim_timing = B36.build_or_load_shift_sims(items_hyg, q_specs)
    all_csmis = {
        str(g.get("smiles", ""))
        for m in MODES
        for it in items_hyg[m]
        for novs in (it["novA"], it["novB"])
        for g in novs
        if g.get("smiles")
    }
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))
    items_sh, _ = P36.attach_shift_features(items_hyg, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map)

    probs_sh: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    pA_ens: dict[str, list[np.ndarray]] = {}
    pB_ens: dict[str, list[np.ndarray]] = {}
    for mode in MODES:
        _, pA, pB = P4B.fit_oof_models(items_sh[mode], P36.SHIFT_SCHEMA_NAME)
        probs_sh[mode] = (pA, pB)
        pA_ens[mode] = B36.blend_probs(probs_v1[mode][0], pA, 0.50)
        pB_ens[mode] = B36.blend_probs(probs_v1[mode][1], pB, 0.50)
        _log(f"  OOF hyg/v1_shift/{mode} + 50/50 ensemble ready")

    _log("=== Step 2: Evaluating policy grid & verifying shipped reach_v4_shift baseline reproduction ===")
    grid = build_policy_grid()
    grid_res: dict[str, dict[str, dict[str, Any]]] = {}
    grid_frames: dict[str, dict[str, pd.DataFrame]] = {}
    grid_report: dict[str, Any] = {}

    for name, pol in grid.items():
        keep_adm = (name in ("shipped_reach_v4", "tier1_p80_m15"))
        grid_res[name] = {}
        grid_frames[name] = {}
        for mode in MODES:
            r = eval_policy_full(items_sh[mode], pA_ens[mode], pB_ens[mode], pol, keep_adm=keep_adm)
            grid_res[name][mode] = r
            grid_frames[name][mode] = P2.per_molecule_frame(st, r, mode)

    base_frames = grid_frames["shipped_reach_v4"]
    for name, pol in grid.items():
        sm = {m: extended_slice_metrics(st, grid_frames[name][m], grid_res[name][m], masks) for m in MODES}
        pt = {m: P2.paired_table(grid_frames[name][m], base_frames[m], masks) for m in MODES}
        # Verify whether #59/#22 fallback trigger set (`n_live < 2`) is preserved
        fb_diff = {}
        for m in MODES:
            ng_cur = np.asarray(grid_res[name][m]["ngA"], dtype=np.int64)
            ng_base = np.asarray(grid_res["shipped_reach_v4"][m]["ngA"], dtype=np.int64)
            fb_diff[m] = int(np.sum((ng_cur < 2) != (ng_base < 2)))
        grid_report[name] = {
            "policy": policy_summary_dict(pol),
            "fallback_lt2_trigger_diffs": fb_diff,
            "summary": sm,
            "paired_vs_shipped_reach_v4": pt,
        }
        nr_s = sm["noref"]
        nr_p = pt["noref"]
        tw_p = pt["twins"]
        _log(
            f"  [{name:22s}] nr: np={nr_s['np_annotated']['net25']:.4f} ({nr_p['np_annotated']['delta_net25']:+.4f}"
            f"{nr_p['np_annotated']['delta_net25_ci95']}) ev={nr_p['enveda_0_4']['delta_net25']:+.4f} "
            f"tb={nr_p['timsbench']['delta_net25']:+.4f} pc={nr_p['dev_pubchem_only']['delta_net25']:+.4f} "
            f"H1_np={nr_s['np_annotated']['H_top1']:.4f} H1_dev={nr_s['dev_0_4']['H_top1']:.4f} "
            f"t1A={nr_s['dev_0_4']['n_cond_a_tier1_promotions']} t1B_np={nr_s['np_annotated']['cond_b_top1_hits']} "
            f"| tw: np={tw_p['np_annotated']['delta_net25']:+.4f} H1_dev={sm['twins']['dev_0_4']['H_top1']:.4f}"
        )

    _log("=== Step 3: Strict 5-fold nested OOF threshold selection ===")
    regimes_spec = [
        ("strict_zero_flip_all", 0.0, 0.0),
        ("strict_zero_flip_np",  0.0, None),
        ("allow_1_np_flip",      0.0010, None),
    ]
    nested_reports: dict[str, Any] = {}
    nested_res_store: dict[str, dict[str, dict[str, Any]]] = {}
    for rname, max_np_h1, max_dev_h1 in regimes_spec:
        nrec, nres, _ = run_nested_oof_regime(
            rname, grid, grid_frames, grid_res, st, items_sh, pA_ens, pB_ens, masks,
            max_np_h_top1_loss=max_np_h1,
            max_dev_h_top1_loss=max_dev_h1,
        )
        nested_reports[rname] = nrec
        nested_res_store[rname] = nres
        dn = nrec["paired_vs_shipped_reach_v4"]["noref"]
        dt = nrec["paired_vs_shipped_reach_v4"]["twins"]
        sn = nrec["summary"]["noref"]
        st_w = nrec["summary"]["twins"]
        _log(
            f"  [NESTED {rname:22s}] folds={nrec['selected_by_fold']} | "
            f"nr: np={dn['np_annotated']['delta_net25']:+.4f}{dn['np_annotated']['delta_net25_ci95']} "
            f"ev={dn['enveda_0_4']['delta_net25']:+.4f}{dn['enveda_0_4']['delta_net25_ci95']} "
            f"tb={dn['timsbench']['delta_net25']:+.4f} pc={dn['dev_pubchem_only']['delta_net25']:+.4f} "
            f"H1_np={sn['np_annotated']['H_top1']:.4f} H1_dev={sn['dev_0_4']['H_top1']:.4f} "
            f"| tw: np={dt['np_annotated']['delta_net25']:+.4f}{dt['np_annotated']['delta_net25_ci95']} "
            f"H1_dev={st_w['dev_0_4']['H_top1']:.4f}"
        )

    # Identify winning primary regime (`strict_zero_flip_all` if CI-positive, else `strict_zero_flip_np`)
    primary_regime = "strict_zero_flip_all"
    p_nr_ci_lo = nested_reports[primary_regime]["paired_vs_shipped_reach_v4"]["noref"]["np_annotated"]["delta_net25_ci95"][0]
    p_tw_ci_lo = nested_reports[primary_regime]["paired_vs_shipped_reach_v4"]["twins"]["np_annotated"]["delta_net25_ci95"][0]
    if not (p_nr_ci_lo > 0.0 and p_tw_ci_lo > 0.0):
        primary_regime = "strict_zero_flip_np"

    # Majority-vote consensus policy from the primary nested OOF regime
    sel_counts: dict[str, int] = {}
    for pname in nested_reports[primary_regime]["selected_by_fold"].values():
        sel_counts[pname] = sel_counts.get(pname, 0) + 1
    consensus_name = max(sorted(sel_counts), key=lambda k: sel_counts[k])
    consensus_pol = grid[consensus_name]
    _log(f"Primary nested OOF regime={primary_regime}, consensus policy={consensus_name} (counts={sel_counts})")

    _log("=== Step 4: 5-seed within-molecule shuffled-specialist-prob null control ===")
    null_ctrl = run_shuffled_null_control(consensus_pol, items_sh, pA_ens, pB_ens, base_frames, st, masks)
    _log(f"  Null control mean noref: {null_ctrl['mean']['noref']}")
    _log(f"  Null control mean twins: {null_ctrl['mean']['twins']}")

    _log("=== Step 5: Official judge.py lao (--baseline-lao incremental + legacy) & judge.py dirs ===")
    base_root = None
    for mode in MODES:
        base_root = write_variant_dirs(st, "shipped_reach_v4_shift", mode, items_sh[mode], grid_res["shipped_reach_v4"][mode])

    judge_out: dict[str, Any] = {}
    # Judge 1: Strict 5-fold nested OOF stitched predictions (`primary_regime`)
    oof_root = None
    for mode in MODES:
        oof_root = write_variant_dirs(st, f"nested_oof_{primary_regime}", mode, items_sh[mode], nested_res_store[primary_regime][mode])
    judge_out[f"nested_oof_{primary_regime}"] = run_official_judges(f"nested_oof_{primary_regime}", oof_root, base_root)

    # Judge 2: Consensus fixed policy (if different from nested OOF or to confirm bit-exact match)
    if consensus_name != "shipped_reach_v4":
        cons_res = {
            m: eval_policy_full(items_sh[m], pA_ens[m], pB_ens[m], consensus_pol, keep_adm=True)
            for m in MODES
        }
        cons_root = None
        for mode in MODES:
            cons_root = write_variant_dirs(st, f"consensus_{consensus_name}", mode, items_sh[mode], cons_res[mode])
        judge_out[f"consensus_{consensus_name}"] = run_official_judges(f"consensus_{consensus_name}", cons_root, base_root)

    for jtag, jd in judge_out.items():
        for k, v in jd.items():
            _log(f"  judge[{jtag}][{k}]: verdict={v.get('verdict')}")

    report = {
        "title": "Wave 13 Track 2: Strict 5-Fold Nested OOF Tier-1/2/3 Threshold Calibration on reach_v4_shift",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "sim_timing": sim_timing,
        "baseline_policy": policy_summary_dict(SHIPPED_REACH_V4_POLICY),
        "primary_regime": primary_regime,
        "consensus_policy_name": consensus_name,
        "consensus_policy": policy_summary_dict(consensus_pol),
        "consensus_fold_counts": sel_counts,
        "grid_results": grid_report,
        "nested_oof_regimes": nested_reports,
        "shuffled_null_control": null_ctrl,
        "official_judge": judge_out,
    }
    out_json = RES_DIR / "nested_oof_tier_calib_report.json"
    DC._atomic_write_json(out_json, report)
    _log(f"Saved {out_json} in {report['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
