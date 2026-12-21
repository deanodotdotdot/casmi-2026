#!/usr/bin/env python3
"""Wave 20C Phase 2 — Step 3: Post-Neural Standalone Reranking & Coupled 5-Condition
`boardsim_ac dev_2_3` (`m7_probes` + Real `637-NP` Class 3A/3B) Evaluation.

Directly compares:
  - `w19a` (`w19a_0501_mass_vnp` / `w19a_w18e_mass_vnp`, shipped Top-25 baseline)
  - `w20c_4a` (`E2 Bioactive-898k` tiered parents + `E1 Batch-NB Top-3`, anchored `ps>=1.50` Top-25)
  - `w20c_5b` (`E1 + E2 + E3 2-Step Cascades`, anchored `ps>=1.50` Top-25, when included in delta pass)
on top of BOTH `base_0501` (`w18_0500_lse_fiora_v2`) and `base_w18e` (`postBDN_k1_idf_w0.35`),
with direct head-to-head paired deltas & cluster-paired 95% CIs vs BOTH base AND `w19a`!

Evaluates all 3 placement families under strict nested canonical 5-fold OOF (`folds 0..4`,
matching W19A's canonical split, with cluster-paired bootstrap 95% CIs):
  1. `k1_r2r3_t30_k25`               — Exact W19A shipped `KEEP1` placement (`k2=2, tau2=3.0, k3=1, tau3=3.0`,
                                       strictly `H_top1 == 0.0000` asserted, both condition-OOF and regime-blind!).
  2. `k1_r2r3_t30_k25_plus_T6_tail`  — Rank 2/3 + tail slots `#4..#12` (fixed & strict nested OOF,
                                       strictly `H_top1 == 0.0000` asserted).
  3. `cal_rank1_diag`                — Diagnostic calibrated Rank-1 rule (fixed Pareto points `tau1 in {3,4,5,6}`
                                       + strict nested OOF with non-regression guard on C1/C2A/Enveda/TIMS,
                                       for direct comparison with Day-2 Slot #3 `--probe generated-at-place`).

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1` leakage, zero `pickle`.
Pass `--dry-run-synthetic` for a 0-CU end-to-end verification using real W19A cached scores on cached rows
and deterministic synthetic scores on net-new rows before allocating any Colab GPU.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import eval_w19a_tiered_and_topk as W19A_T  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_colab_score_delta as P2S  # noqa: E402

WORK_DIR = OUT / "w20c_mass_vnp_v2"
PACK_DIR = WORK_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent
W19A_WORK_FALLBACK = Path("/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp")

TAU_R1_GRID: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 1e6)
PS_MIN_GRID: tuple[float, ...] = (0.0, 0.20, 0.30, 0.50)

W19A_FEAT_COLS: list[str] = ["z_cv2", "z_w13_h2", "z_w13_h1", "z_ana", "ps_modcos", "best_logodds", "log1p_npar"]
W20C_4A_FEAT_COLS: list[str] = [
    "z_cv2", "z_w13_h2", "z_w13_h1", "z_ana",
    "ps_modcos", "best_logodds", "log1p_npar_t0", "log1p_npar_t1", "any_t0_f",
    "batch_ps_modcos", "log1p_npar_e1",
]
W20C_5B_FEAT_COLS: list[str] = W20C_4A_FEAT_COLS + ["ps_2step", "lo_2step", "log1p_npar_e3", "any_1step_f"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Bounded Tiered KEEP1 Placement (`#4..#12` Tail Support, Strict `H_top1 == 0`)
# ---------------------------------------------------------------------------

def place_tiered_keep1_bounded(
    db_top25_keys: Sequence[str],
    db_top25_neural: Sequence[float],
    virtual_cands: Sequence[Mapping[str, Any]],
    *,
    lib_max: float,
    lib_gate: float = 0.80,
    db_shortlist_keys: set[str] | None = None,
    score_key: str = "score_p2_oof",
    neural_key: str = "s_neural_virt",
    top_k: int = 25,
    k2: int = 2,
    tau2: float = 3.0,
    k3: int = 1,
    tau3: float = 3.0,
    k_tail: int = 0,
    r_tail: int = 4,
    r_tail_max: int = 12,
    tau_tail: float = 1.5,
) -> tuple[list[str], dict[str, Any]]:
    """Strict KEEP1 (`H_top1 == 0.0000`) placement supporting Rank 2 + Rank 3 + bounded tail
    slots `r_tail..r_tail_max` (1-based DB ranks, e.g., `#4..#12`).

    Matches `eval_w19a_tiered_and_topk.place_tiered_keep1` bit-for-bit when `k_tail == 0`
    or `r_tail_max >= 25`.
    """
    base_keys = [str(k) for k in db_top25_keys[:top_k]]
    if lib_max >= lib_gate or not virtual_cands or not base_keys:
        return base_keys, {"n_inserted": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0, "lib_gated": bool(lib_max >= lib_gate)}

    excl = set(base_keys)
    if db_shortlist_keys is not None:
        excl = excl | db_shortlist_keys

    elig: list[Mapping[str, Any]] = []
    seen_v: set[str] = set()
    for vc in sorted(virtual_cands, key=lambda c: float(c.get(score_key, -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen_v:
            continue
        seen_v.add(ck)
        elig.append(vc)
    if not elig:
        return base_keys, {"n_inserted": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0, "lib_gated": False}

    def _vn(vc: Mapping[str, Any]) -> float:
        return float(vc.get(neural_key, float("nan")))

    n_db = len(base_keys)
    db_n = [float(db_top25_neural[i]) if i < len(db_top25_neural) else float("nan") for i in range(n_db)]

    before_slot: dict[int, list[str]] = {}
    used_idx: set[int] = set()
    n_r2 = n_r3 = n_tail = 0

    # Tier R2 (before DB index 1 -> Rank 2)
    if k2 > 0 and n_db >= 2 and math.isfinite(db_n[1]):
        r2_ref = db_n[1]
        for vi, vc in enumerate(elig):
            if n_r2 >= k2:
                break
            vn = _vn(vc)
            if math.isfinite(vn) and (vn - r2_ref) >= float(tau2):
                before_slot.setdefault(1, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_r2 += 1
            elif n_r2 == 0:
                break

    # Tier R3 (before DB index 2 -> Rank 3+)
    if k3 > 0 and n_db >= 3 and math.isfinite(db_n[2]):
        r3_ref = db_n[2]
        for vi, vc in enumerate(elig):
            if n_r3 >= k3:
                break
            if vi in used_idx:
                continue
            vn = _vn(vc)
            if math.isfinite(vn) and (vn - r3_ref) >= float(tau3):
                before_slot.setdefault(2, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_r3 += 1

    # Tier Tail (bounded 1-based DB ranks `r_tail..r_tail_max`, e.g., #4..#12 -> 0-based `3..11`)
    if k_tail > 0 and n_db >= r_tail:
        start_idx = max(2, int(r_tail) - 1)
        end_idx = min(n_db, int(r_tail_max))
        for vi, vc in enumerate(elig):
            if n_tail >= k_tail:
                break
            if vi in used_idx:
                continue
            vn = _vn(vc)
            if not math.isfinite(vn):
                continue
            placed_slot = None
            for slot_idx in range(start_idx, end_idx):
                sn = db_n[slot_idx]
                if math.isfinite(sn) and (vn - sn) >= float(tau_tail):
                    placed_slot = slot_idx
                    break
            if placed_slot is not None:
                before_slot.setdefault(placed_slot, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_tail += 1

    if not used_idx:
        return base_keys, {"n_inserted": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0, "lib_gated": False}

    out: list[str] = []
    for i, db_k in enumerate(base_keys):
        if i > 0 and i in before_slot:
            out.extend(before_slot[i])
        out.append(db_k)
        if len(out) >= top_k:
            break
    final_keys = out[:top_k]
    assert len(final_keys) <= top_k
    assert len(final_keys) == len(set(final_keys))
    assert final_keys[0] == base_keys[0], "KEEP1 Rank-1 lock violated!"
    return final_keys, {"n_inserted": n_r2 + n_r3 + n_tail, "n_r2": n_r2, "n_r3": n_r3, "n_tail": n_tail, "lib_gated": False}


def place_calibrated_rank1_with_r2r3_fallback(
    db_top25_keys: Sequence[str],
    db_top25_neural: Sequence[float],
    virtual_cands: Sequence[Mapping[str, Any]],
    *,
    lib_max: float,
    lib_gate: float = 0.80,
    db_shortlist_keys: set[str] | None = None,
    score_key: str = "score_p2_oof",
    neural_key: str = "s_neural_virt",
    top_k: int = 25,
    tau1: float = 4.0,
    ps1_min: float = 0.30,
    k2: int = 2,
    tau2: float = 3.0,
    k3: int = 1,
    tau3: float = 3.0,
) -> tuple[list[str], dict[str, Any]]:
    """Diagnostic calibrated Rank-1 rule built strictly on top of `k1_r2r3_t30_k25`:
      - If `lib_max < 0.80` and top virtual candidate clears BOTH `s_virt - db[0] >= tau1`
        AND `max(ps_modcos, batch_ps_modcos) >= ps1_min`, place it at Rank 1 (and evaluate
        remaining virtuals through the exact same R2/R3 KEEP1 ladder!).
      - Otherwise fall back identically to `k1_r2r3_t30_k25`!
    """
    base_keys = [str(k) for k in db_top25_keys[:top_k]]
    if lib_max >= lib_gate or not virtual_cands or not base_keys:
        return base_keys, {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "lib_gated": bool(lib_max >= lib_gate)}

    excl = set(base_keys)
    if db_shortlist_keys is not None:
        excl = excl | db_shortlist_keys

    elig: list[Mapping[str, Any]] = []
    seen_v: set[str] = set()
    for vc in sorted(virtual_cands, key=lambda c: float(c.get(score_key, -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen_v:
            continue
        seen_v.add(ck)
        elig.append(vc)
    if not elig:
        return base_keys, {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "lib_gated": False}

    v0 = elig[0]
    v0_n = float(v0.get(neural_key, float("nan")))
    v0_ps = max(float(v0.get("ps_modcos", 0.0)), float(v0.get("batch_ps_modcos", 0.0)))
    d0 = float(db_top25_neural[0]) if len(db_top25_neural) >= 1 else float("nan")
    fire_r1 = math.isfinite(v0_n) and math.isfinite(d0) and ((v0_n - d0) >= float(tau1)) and (v0_ps >= float(ps1_min))
    if not fire_r1:
        fk, info = place_tiered_keep1_bounded(
            base_keys, db_top25_neural, elig, lib_max=lib_max, lib_gate=lib_gate,
            db_shortlist_keys=db_shortlist_keys, score_key=score_key, neural_key=neural_key,
            top_k=top_k, k2=k2, tau2=tau2, k3=k3, tau3=tau3, k_tail=0,
        )
        return fk, {**info, "n_r1": 0}

    # Rank-1 override fired: place v0 at Rank 1, then run R2/R3 KEEP1 on remaining virtuals vs base_keys
    v0_ck = str(v0["comp_key"])
    rem_elig = elig[1:]
    sub_keys, sub_info = place_tiered_keep1_bounded(
        base_keys, db_top25_neural, rem_elig, lib_max=lib_max, lib_gate=lib_gate,
        db_shortlist_keys=(set(db_shortlist_keys) | {v0_ck}) if db_shortlist_keys is not None else {v0_ck},
        score_key=score_key, neural_key=neural_key, top_k=top_k - 1,
        k2=max(0, k2 - 1), tau2=tau2, k3=k3, tau3=tau3, k_tail=0,
    )
    final_keys = [v0_ck] + [k for k in sub_keys if k != v0_ck]
    final_keys = final_keys[:top_k]
    assert len(final_keys) == len(set(final_keys))
    return final_keys, {
        "n_inserted": 1 + int(sub_info["n_inserted"]),
        "n_r1": 1,
        "n_r2": int(sub_info["n_r2"]),
        "n_r3": int(sub_info["n_r3"]),
        "lib_gated": False,
    }


# ---------------------------------------------------------------------------
# Helpers: Cache Snapshot, Synthetic Scores, Standalone & Paired Comparisons
# ---------------------------------------------------------------------------

def _ensure_local_baseline_cache(name: str) -> Path:
    dst = WORK_DIR / name
    if dst.is_file():
        return dst
    src = W19A_WORK_FALLBACK / name
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        log(f"Copied verified W19A baseline cache {name} -> {dst}")
    return dst


def _make_hybrid_synthetic_neural(
    full_pairs: pd.DataFrame,
    w19a_neural_df: pd.DataFrame,
    top_union_meta: pd.DataFrame,
) -> pd.DataFrame:
    """0-CU dry-run neural score table:
      - Uses REAL W19A T4 cached pointwise scores for every cached `(ds, mid, smiles)` pair!
      - Generates deterministic synthetic scores (`seed=20261212`) ONLY for net-new pairs + AnaCross!
    """
    key_cols = ["dataset", "molecule_id", "smiles"]
    meta_u = top_union_meta.drop_duplicates(subset=key_cols, keep="first")[
        key_cols + ["raw_ens4", "raw_h1", "is_answer"]
    ]
    df = full_pairs[key_cols + ["comp_key", "formula_key", "mol_idx", "in_w19a_cache"]].merge(
        meta_u, on=key_cols, how="left", validate="one_to_one"
    ).merge(
        w19a_neural_df[key_cols + list(P2S.POINTWISE_COLS) + ["anacross_3a", "anacross_3b"]],
        on=key_cols, how="left", validate="one_to_one",
    )

    rng = np.random.default_rng(20261212)
    miss = ~df["in_w19a_cache"].astype(bool).to_numpy()
    n_m = int(miss.sum())
    if n_m > 0:
        ans_m = df.loc[miss, "is_answer"].fillna(False).to_numpy(dtype=np.float64)
        e4_m = np.nan_to_num(df.loc[miss, "raw_ens4"].to_numpy(dtype=np.float64), nan=0.35)
        for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B"):
            df.loc[miss, k] = (e4_m + rng.normal(0.0, 0.015, n_m)).astype(np.float32)
        df.loc[miss, "rk_mean"] = np.mean([df.loc[miss, k].to_numpy() for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")], axis=0).astype(np.float32)
        g2 = np.clip(0.25 + 0.35 * ans_m + 0.25 * e4_m + rng.normal(0.0, 0.08, n_m), 0.0, 1.0).astype(np.float32)
        fi = np.clip(0.22 + 0.32 * ans_m + 0.22 * e4_m + rng.normal(0.0, 0.09, n_m), 0.0, 1.0).astype(np.float32)
        df.loc[miss, "g2_hybrid"] = g2
        df.loc[miss, "g2_cos"] = g2
        df.loc[miss, "g2_ent"] = g2
        df.loc[miss, "fiora_hybrid"] = fi
        df.loc[miss, "fiora_entropy"] = fi
        df.loc[miss, "fiora_cosine"] = fi
        df.loc[miss, "fiora_n_spec"] = np.int32(3)
        df.loc[miss, "flare_v1"] = (0.20 + 0.12 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss, "flare_v2"] = (0.22 + 0.14 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss, "w13_h2"] = (0.15 + 0.10 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss, "w13_h1"] = np.nan_to_num(df.loc[miss, "raw_h1"].to_numpy(dtype=np.float32), nan=0.0)
        df.loc[miss, "anacross_3a"] = (0.50 * ans_m + rng.normal(0.0, 0.4, n_m)).astype(np.float32)
        df.loc[miss, "anacross_3b"] = (0.25 * ans_m + rng.normal(0.0, 0.4, n_m)).astype(np.float32)

    df["g2_fiora_14"] = (0.86 * df["g2_hybrid"].fillna(0.0) + 0.14 * df["fiora_hybrid"].fillna(0.0)).astype(np.float32)
    df["comb_v2_fiora"] = (
        4.654318 * (
            0.201548 * df["rk_mean"].fillna(0.0) / 0.066721
            + 0.374135 * df["g2_fiora_14"] / 0.113369
            + 0.181710 * df["flare_v1"].fillna(0.0) / 0.045764
            + 0.242607 * df["flare_v2"].fillna(0.0) / 0.039133
        )
    ).astype(np.float32)
    return df.drop(columns=["raw_ens4", "raw_h1", "is_answer"])


def _attach_db_aligned_score(neural_df: pd.DataFrame, anchors: Mapping, cv2_cfg: Mapping) -> pd.DataFrame:
    out = neural_df.copy()
    aligned = np.empty(len(out), dtype=np.float64)
    for i, r in enumerate(out.itertuples(index=False)):
        anc = anchors.get((str(r.dataset), str(r.molecule_id)))
        if anc is not None:
            aligned[i] = PU.align_single_virtual_to_db_anchor(
                (float(r.rk_A), float(r.rk_B), float(r.rk_sim67), float(r.rk_f30B)),
                float(r.g2_hybrid), float(r.fiora_hybrid), float(r.flare_v1), float(r.flare_v2),
                anc, cv2_cfg, fiora_alpha=0.14,
            )
        else:
            aligned[i] = float(r.comb_v2_fiora)
    out["s_neural_virt"] = aligned.astype(np.float32)
    return out


def _standalone_metrics_w20c(
    df_cond: pd.DataFrame,
    score_col: str,
    queries_df: pd.DataFrame,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute standalone per-cohort MRR@25 & Recall@{1,5,10,25}, returning `(metrics, mrr_vec)`."""
    s_df = df_cond.sort_values(["dataset", "molecule_id", score_col], ascending=[True, True, False], kind="mergesort")
    by_dm: dict[tuple[str, str], np.ndarray] = {}
    for (ds, mid), g in s_df.groupby(["dataset", "molecule_id"], sort=False):
        by_dm[(str(ds), str(mid))] = g["is_answer"].to_numpy(dtype=bool)

    n_q = len(queries_df)
    mrr_all = np.zeros(n_q, dtype=np.float64)
    r_all = np.full(n_q, 999999, dtype=np.int64)
    cohort_idx: dict[str, list[int]] = {
        "overall_dev_2_3": [],
        "np_637_pooled": [],
        "enveda_natural_products": [],
        "timsbench_plant_standards": [],
        "gnps_timstof_coconut": [],
        "gnps_timstof_np_analog": [],
    }
    for i, r in enumerate(queries_df.itertuples(index=False)):
        dm = (str(r.dataset), str(r.molecule_id))
        cohort_idx["overall_dev_2_3"].append(i)
        cname = W19A_E._canonical_cohort(str(r.dataset), str(r.stratum_source))
        if cname in cohort_idx:
            cohort_idx[cname].append(i)
        if cname in W19A_E.NP_COHORTS:
            cohort_idx["np_637_pooled"].append(i)
        ans = by_dm.get(dm)
        if ans is not None:
            pos = np.flatnonzero(ans)
            if len(pos) > 0:
                rk = int(pos[0]) + 1
                r_all[i] = rk
                if rk <= 25:
                    mrr_all[i] = 1.0 / float(rk)

    out: dict[str, Any] = {}
    for cname, idxs in cohort_idx.items():
        if not idxs:
            continue
        ia = np.asarray(idxs, dtype=np.int64)
        n = len(ia)
        out[cname] = {
            "n": n,
            "mrr_at_25": round(float(mrr_all[ia].mean()), 5),
            "recall_at_1": round(float((r_all[ia] <= 1).mean()), 5),
            "recall_at_5": round(float((r_all[ia] <= 5).mean()), 5),
            "recall_at_10": round(float((r_all[ia] <= 10).mean()), 5),
            "recall_at_25": round(float((r_all[ia] <= 25).mean()), 5),
        }
    out["np_balanced_3cohort"] = {
        "n": 637,
        "mrr_at_25": round(float(np.mean([out[c]["mrr_at_25"] for c in W19A_E.NP_COHORTS])), 5),
        "recall_at_1": round(float(np.mean([out[c]["recall_at_1"] for c in W19A_E.NP_COHORTS])), 5),
        "recall_at_25": round(float(np.mean([out[c]["recall_at_25"] for c in W19A_E.NP_COHORTS])), 5),
    }
    return out, mrr_all


def _build_system_luts(
    sys_name: str,
    cand_df: pd.DataFrame,
    neural_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    feat_cols: list[str],
    uniq_folds: list[str],
) -> dict[str, Any]:
    """Merge Top-25 candidates with Phase-2 neural scores and build BOTH:
      1. `nested_cond_oof`: strict nested 5-fold OOF per condition (`base`, `3a`, `3b`).
      2. `regime_blind_base_oof`: outer-fold weights fit strictly on `base` (`==3a`) folds `!= f`,
         applied identically to `base`, `3a`, AND `3b` in held-out fold `f`!
    """
    join_cols = [
        "dataset", "molecule_id", "smiles", "rk_mean", "g2_hybrid", "fiora_hybrid", "g2_fiora_14",
        "flare_v1", "flare_v2", "w13_h2", "w13_h1", "anacross_3a", "anacross_3b",
        "comb_v2_fiora", "s_neural_virt",
    ]
    merged = cand_df.merge(neural_df[join_cols], on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    n_miss = int(merged["s_neural_virt"].isna().sum())
    assert n_miss == 0, f"[{sys_name}] {n_miss} candidate rows missing Phase-2 neural scores!"

    merged["anacross_cond"] = np.where(
        merged["condition"].astype(str) == "3b",
        merged["anacross_3b"].to_numpy(dtype=np.float64),
        merged["anacross_3a"].to_numpy(dtype=np.float64),
    )
    merged["log1p_npar"] = np.log1p(np.maximum(merged["n_par"].to_numpy(dtype=np.float64), 0.0))
    if "n_par_t0" in merged.columns:
        merged["log1p_npar_t0"] = np.log1p(np.maximum(merged["n_par_t0"].to_numpy(dtype=np.float64), 0.0))
        merged["log1p_npar_t1"] = np.log1p(np.maximum(merged["n_par_t1"].to_numpy(dtype=np.float64), 0.0))
        merged["log1p_npar_e1"] = np.log1p(np.maximum(merged["n_par_e1"].to_numpy(dtype=np.float64), 0.0))
        merged["any_t0_f"] = merged["any_t0"].astype(np.float64)
        merged["log1p_npar_e3"] = np.log1p(np.maximum(merged["n_par_e3"].to_numpy(dtype=np.float64), 0.0))
        merged["any_1step_f"] = merged["any_1step"].astype(np.float64)
    else:
        merged["batch_ps_modcos"] = 0.0

    # Prepare per-condition z-scored feature DataFrames
    sub_by_cond: dict[str, pd.DataFrame] = {}
    for cond in ("base", "3a", "3b"):
        sub = merged[merged["condition"] == cond].copy().reset_index(drop=True)
        q_int = sub["query_idx"].to_numpy(dtype=np.int64)
        sub["z_cv2"] = W19A_E._zscore_within_group(sub["s_neural_virt"].to_numpy(np.float64), q_int)
        sub["z_w13_h2"] = W19A_E._zscore_within_group(sub["w13_h2"].to_numpy(np.float64), q_int)
        sub["z_w13_h1"] = W19A_E._zscore_within_group(sub["w13_h1"].to_numpy(np.float64), q_int)
        sub["z_ana"] = W19A_E._zscore_within_group(sub["anacross_cond"].to_numpy(np.float64), q_int)
        sub_by_cond[cond] = sub

    def _pack_luts_from_scores(
        score_out_by_cond: Mapping[str, np.ndarray],
        score_in_by_cond: Mapping[str, Mapping[str, np.ndarray]],
        comb_out_by_cond: Mapping[str, np.ndarray],
        comb_in_by_cond: Mapping[str, Mapping[str, np.ndarray]],
    ) -> tuple[dict, dict, dict, dict]:
        in_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
        out_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
        sa_rep: dict[str, Any] = {}
        sa_mrr_vec: dict[str, np.ndarray] = {}
        for cond in ("base", "3a", "3b"):
            sub = sub_by_cond[cond]
            sc_o = score_out_by_cond[cond]
            if cond in ("3a", "3b"):
                sub_e = sub.copy()
                sub_e["_sc"] = sc_o
                sa_rep[cond], sa_mrr_vec[cond] = _standalone_metrics_w20c(sub_e, "_sc", queries_df)
            ds_c = sub["dataset"].astype(str).to_numpy()
            mid_c = sub["molecule_id"].astype(str).to_numpy()
            ck_c = sub["comp_key"].astype(str).to_numpy()
            sn_c = sub["s_neural_virt"].to_numpy(dtype=np.float64)
            ps_c = sub["ps_modcos"].to_numpy(dtype=np.float64)
            bps_c = sub["batch_ps_modcos"].to_numpy(dtype=np.float64)
            fc = sub["fold"].astype(str).to_numpy()
            for f_out in uniq_folds:
                te_r = np.flatnonzero(fc == f_out)
                if len(te_r):
                    df_te = pd.DataFrame({
                        "ds": ds_c[te_r], "mid": mid_c[te_r], "ck": ck_c[te_r],
                        "sc": sc_o[te_r], "sn": sn_c[te_r], "scmb": comb_out_by_cond[cond][te_r],
                        "ps": ps_c[te_r], "bps": bps_c[te_r],
                    }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                    for (dk, mk), grp in df_te.groupby(["ds", "mid"], sort=False):
                        out_luts[f_out][(cond, str(dk), str(mk))] = [
                            {
                                "comp_key": str(r.ck), "score_p2_oof": float(r.sc),
                                "s_neural_virt": float(r.sn), "s_virt_comb_aligned": float(r.scmb),
                                "ps_modcos": float(r.ps), "batch_ps_modcos": float(r.bps),
                            }
                            for r in grp.itertuples(index=False)
                        ]
                tr_r = np.flatnonzero(fc != f_out)
                if len(tr_r):
                    df_tr = pd.DataFrame({
                        "ds": ds_c[tr_r], "mid": mid_c[tr_r], "ck": ck_c[tr_r],
                        "sc": score_in_by_cond[cond][f_out][tr_r], "sn": sn_c[tr_r],
                        "scmb": comb_in_by_cond[cond][f_out][tr_r], "ps": ps_c[tr_r], "bps": bps_c[tr_r],
                    }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                    for (dk, mk), grp in df_tr.groupby(["ds", "mid"], sort=False):
                        in_luts[f_out][(cond, str(dk), str(mk))] = [
                            {
                                "comp_key": str(r.ck), "score_p2_oof": float(r.sc),
                                "s_neural_virt": float(r.sn), "s_virt_comb_aligned": float(r.scmb),
                                "ps_modcos": float(r.ps), "batch_ps_modcos": float(r.bps),
                            }
                            for r in grp.itertuples(index=False)
                        ]
        return in_luts, out_luts, sa_rep, sa_mrr_vec

    # Protocol 1: Condition-specific strict nested 5-fold OOF (exact W19A comparison)
    cond_out: dict[str, np.ndarray] = {}
    cond_in: dict[str, dict[str, np.ndarray]] = {}
    comb_out: dict[str, np.ndarray] = {}
    comb_in: dict[str, dict[str, np.ndarray]] = {}
    weights_cond: dict[str, Any] = {}
    base_fit_cache: dict[str, Any] = {}
    for cond in ("base", "3a", "3b"):
        sub = sub_by_cond[cond]
        X = np.nan_to_num(sub[feat_cols].to_numpy(dtype=np.float64), nan=0.0)
        q_int = sub["query_idx"].to_numpy(dtype=np.int64)
        fc = sub["fold"].astype(str).to_numpy()
        y = sub["is_answer"].to_numpy(dtype=bool)
        fit = W19A_E.fit_strict_nested_oof_scores(X, y, q_int, fc)
        cond_out[cond] = fit["outer_oof"]
        cond_in[cond] = fit["inner_train_scores"]
        weights_cond[cond] = fit["outer_weights"]
        if cond == "base":
            base_fit_cache = fit
        ps_eff = np.maximum(sub["ps_modcos"].to_numpy(np.float64), sub["batch_ps_modcos"].to_numpy(np.float64))
        route_v = sub["best_logodds"].to_numpy(np.float64) + 0.5 * sub["log1p_npar"].to_numpy(np.float64)
        gfit = W19A_E._fit_nested_gate_combo(sub["s_neural_virt"].to_numpy(np.float64), ps_eff, route_v, y, q_int, fc)
        comb_out[cond] = gfit["outer_oof"]
        comb_in[cond] = gfit["inner_train_scores"]

    in_cond, out_cond, sa_cond, sa_mrr_cond = _pack_luts_from_scores(cond_out, cond_in, comb_out, comb_in)

    # Protocol 2: Regime-blind single-weight OOF (weights fit strictly on `base` folds != f, applied to ALL conditions!)
    w_base_by_fold = {f: np.asarray(base_fit_cache["outer_weights"][f], dtype=np.float64) for f in uniq_folds}
    # Precompute strictly nested inner base weights (fit on folds not in {f_out, f_in}) for zero 2nd-order leak!
    sub_b = sub_by_cond["base"]
    X_b = np.nan_to_num(sub_b[feat_cols].to_numpy(dtype=np.float64), nan=0.0)
    q_grps_b = W19A_E._pregroup_queries(
        sub_b["is_answer"].to_numpy(dtype=bool),
        sub_b["query_idx"].to_numpy(dtype=np.int64),
        sub_b["fold"].astype(str).to_numpy(),
    )
    w_base_inner: dict[tuple[str, str], np.ndarray] = {}
    for f_out in uniq_folds:
        for f_in in uniq_folds:
            if f_in == f_out:
                continue
            tr_in = [(rr, al) for qf, rr, al in q_grps_b if qf != f_out and qf != f_in]
            w_base_inner[(f_out, f_in)] = W19A_E._fit_nonneg_weights_on_groups(X_b, tr_in)

    rb_out: dict[str, np.ndarray] = {}
    rb_in: dict[str, dict[str, np.ndarray]] = {}
    for cond in ("base", "3a", "3b"):
        sub = sub_by_cond[cond]
        X = np.nan_to_num(sub[feat_cols].to_numpy(dtype=np.float64), nan=0.0)
        fc = sub["fold"].astype(str).to_numpy()
        sc_rb = np.zeros(len(sub), dtype=np.float64)
        for f_out in uniq_folds:
            m_te = fc == f_out
            if m_te.any():
                sc_rb[m_te] = X[m_te] @ w_base_by_fold[f_out]
        rb_out[cond] = sc_rb
        rb_in[cond] = {}
        for f_out in uniq_folds:
            in_arr = np.zeros(len(sub), dtype=np.float64)
            for f_in in uniq_folds:
                if f_in == f_out:
                    continue
                m_in = fc == f_in
                if m_in.any():
                    in_arr[m_in] = X[m_in] @ w_base_inner[(f_out, f_in)]
            rb_in[cond][f_out] = in_arr
    in_rb, out_rb, sa_rb, sa_mrr_rb = _pack_luts_from_scores(rb_out, rb_in, comb_out, comb_in)

    return {
        "feat_cols": feat_cols,
        "weights_cond": weights_cond,
        "weights_regime_blind_base": base_fit_cache["outer_weights"],
        "nested_cond_oof": {"in_luts": in_cond, "out_luts": out_cond, "standalone": sa_cond, "sa_mrr": sa_mrr_cond},
        "regime_blind_oof": {"in_luts": in_rb, "out_luts": out_rb, "standalone": sa_rb, "sa_mrr": sa_mrr_rb},
    }


# ---------------------------------------------------------------------------
# Coupled Policy Evaluators (KEEP1, KEEP1 + T6 Tail, Calibrated Rank-1 Diag)
# ---------------------------------------------------------------------------

def _summarize_np3(mrr_c: np.ndarray, recs: Sequence[Mapping[str, Any]], coh: np.ndarray, di: Mapping[str, int]) -> dict[str, Any]:
    bv = np.array([float(r["base_mrr"]) for r in recs], dtype=np.float64)
    by_c: dict[str, Any] = {}
    for ck in W19A_E.NP_COHORTS:
        m = coh == ck
        bc = float(bv[m].mean()) if m.any() else 0.0
        cc = float(mrr_c[m].mean()) if m.any() else 0.0
        by_c[ck] = {"n": int(m.sum()), "base_mrr": round(bc, 5), "cand_mrr": round(cc, 5), "delta": round(cc - bc, 5)}
    bal_b = float(np.mean([by_c[ck]["base_mrr"] for ck in W19A_E.NP_COHORTS]))
    bal_c = float(np.mean([by_c[ck]["cand_mrr"] for ck in W19A_E.NP_COHORTS]))
    return {
        "n_mols": len(recs),
        "n_empty_db_lists": int(sum(1 for r in recs if len(r["top25_keys"]) == 0)),
        "pooled_base_mrr": round(float(bv.mean()), 5),
        "pooled_cand_mrr": round(float(mrr_c.mean()), 5),
        "pooled_delta": round(float(mrr_c.mean() - bv.mean()), 5),
        "balanced_base_mrr": round(bal_b, 5),
        "balanced_cand_mrr": round(bal_c, 5),
        "balanced_delta": round(bal_c - bal_b, 5),
        "by_cohort": by_c,
        **di,
    }


def eval_policy_grid_nested_oof(
    mode: str,  # "keep1_tiered" | "cal_rank1"
    grid: Sequence[dict[str, Any]],
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    in_luts: Mapping[str, Mapping],
    out_luts: Mapping[str, Mapping],
    m7_weights: Mapping[str, float],
    *,
    neural_key: str = "s_neural_virt",
    optimize_np: bool = False,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Run strict nested 5-fold OOF evaluation returning raw arrays (`cmrr`, `cr1`, `np3a_mrr`,
    `np3b_mrr`) so head-to-head paired CIs vs `w19a` are exact!"""
    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]

    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    uniq_folds = sorted(set(folds.tolist()))
    f_3a = np.asarray([str(r["fold"]) for r in np3a_recs], dtype=object)
    f_3b = np.asarray([str(r["fold"]) for r in np3b_recs], dtype=object)
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)

    def _run_one(top25_k: Sequence[str], db_n: Sequence[float], sl_set: set[str] | frozenset[str], lib_m: float, vcands: Sequence[Mapping], prm: Mapping[str, Any]):
        if mode == "keep1_tiered":
            return place_tiered_keep1_bounded(
                top25_k, db_n, vcands, lib_max=lib_m, lib_gate=0.80,
                db_shortlist_keys=sl_set, neural_key=neural_key,
                k2=int(prm["k2"]), tau2=float(prm["tau2"]),
                k3=int(prm["k3"]), tau3=float(prm["tau3"]),
                k_tail=int(prm["k_tail"]), r_tail=int(prm["r_tail"]),
                r_tail_max=int(prm.get("r_tail_max", 12)), tau_tail=float(prm["tau_tail"]),
            )
        return place_calibrated_rank1_with_r2r3_fallback(
            top25_k, db_n, vcands, lib_max=lib_m, lib_gate=0.80,
            db_shortlist_keys=sl_set, neural_key=neural_key,
            tau1=float(prm["tau1"]), ps1_min=float(prm["ps1_min"]),
            k2=int(prm.get("k2", 2)), tau2=float(prm.get("tau2", 3.0)),
            k3=int(prm.get("k3", 1)), tau3=float(prm.get("tau3", 3.0)),
        )

    # Precompute immutable sets & lookup keys once (0 mathematical change, ~6x faster OOF grid search)
    obs_sl_sets = [frozenset(ar["shortlist_keys"]) for ar in arm_rows]
    obs_truth_sets = [frozenset(om["truth_keys"]) for om in obs]
    obs_lut_keys = [(PU.STRATUM_TO_VIRT_COND[str(om["stratum"])], str(om["dataset"]), str(om["molecule_id"])) for om in obs]
    obs_lib_max = [float(ar["lib_max"]) for ar in arm_rows]
    obs_top25 = [ar["top25_keys"] for ar in arm_rows]

    def _eval_obs(indices: np.ndarray, lut: Mapping, prm: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
        mrrs = np.zeros(len(indices), dtype=np.float64)
        r1s = np.zeros(len(indices), dtype=bool)
        d = {"n_obs_inserted": 0, "n_inserted_total": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
        for j, idx in enumerate(indices.tolist()):
            lm = obs_lib_max[idx]
            ts = obs_truth_sets[idx]
            if lm >= 0.80:
                fk = obs_top25[idx]
                mrrs[j] = base_mrr[idx]
                r1s[j] = base_r1[idx]
                continue
            vc = lut.get(obs_lut_keys[idx], ())
            if not vc:
                mrrs[j] = base_mrr[idx]
                r1s[j] = base_r1[idx]
                continue
            fk, info = _run_one(obs_top25[idx], db_vec_obs[idx], obs_sl_sets[idx], lm, vc, prm)
            mrrs[j] = PU.mrr_at_k(fk, ts, k=25)
            r1s[j] = bool(fk and fk[0] in ts)
            if info["n_inserted"] > 0:
                d["n_obs_inserted"] += 1
                d["n_inserted_total"] += int(info["n_inserted"])
                d["n_r1"] += int(info.get("n_r1", 0))
                d["n_r2"] += int(info.get("n_r2", 0))
                d["n_r3"] += int(info.get("n_r3", 0))
                d["n_tail"] += int(info.get("n_tail", 0))
        return mrrs, r1s, d

    def _eval_np(recs: Sequence[Mapping], indices: np.ndarray, vcond: str, lut: Mapping, prm: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, int]]:
        mrrs = np.zeros(len(indices), dtype=np.float64)
        d = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
        for j, idx in enumerate(indices.tolist()):
            rec = recs[idx]
            lm = float(rec["lib_max"])
            if lm >= 0.80:
                mrrs[j] = float(rec["base_mrr"])
                continue
            vc = lut.get((vcond, str(rec["dataset"]), str(rec["molecule_id"])), ())
            if not vc:
                mrrs[j] = float(rec["base_mrr"])
                continue
            fk, info = _run_one(rec["top25_keys"], rec["db_top25_n"], rec["shortlist_set"], lm, vc, prm)
            mrrs[j] = PU.mrr_at_k(fk, rec["truth_set"], k=25)
            if info["n_inserted"] > 0:
                d["n_inserted"] += 1
                d["n_r1"] += int(info.get("n_r1", 0))
                d["n_r2"] += int(info.get("n_r2", 0))
                d["n_r3"] += int(info.get("n_r3", 0))
                d["n_tail"] += int(info.get("n_tail", 0))
        return mrrs, d

    cmrr = np.zeros(len(obs), dtype=np.float64)
    cr1 = np.zeros(len(obs), dtype=bool)
    np3a_mrr = np.zeros(len(np3a_recs), dtype=np.float64)
    np3b_mrr = np.zeros(len(np3b_recs), dtype=np.float64)
    picked: dict[str, dict[str, Any]] = {}
    agg_d = {"n_obs_inserted": 0, "n_inserted_total": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
    d3a = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
    d3b = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}

    for f in uniq_folds:
        tr_idx, te_idx = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        tr_3a, te_3a = np.flatnonzero(f_3a != f), np.flatnonzero(f_3a == f)
        tr_3b, te_3b = np.flatnonzero(f_3b != f), np.flatnonzero(f_3b == f)
        if len(grid) == 1:
            best_prm = dict(grid[0])
        else:
            in_lut = in_luts[f]
            tr_st, tr_ds, tr_base = strata[tr_idx], ds_arr[tr_idx], base_mrr[tr_idx]
            best_i, best_val = 0, -1e9
            for gi, prm in enumerate(grid):
                v_tr, _, _ = _eval_obs(tr_idx, in_lut, prm)
                ev_m = tr_ds == "enveda_natural_products"
                tb_m = tr_ds == "timsbench_plant_standards"
                if ev_m.any() and float(v_tr[ev_m].mean() - tr_base[ev_m].mean()) < -0.0002:
                    continue
                if tb_m.any() and float(v_tr[tb_m].mean() - tr_base[tb_m].mean()) < -1e-6:
                    continue
                bad = False
                for st_g, tol in (("Class1_twins", -0.0002), ("Class2A_coconut", -1e-6), ("Class2B_unannot", -1e-6)):
                    ms = tr_st == st_g
                    if ms.any() and float(v_tr[ms].mean() - tr_base[ms].mean()) < tol:
                        bad = True
                        break
                if bad:
                    continue
                sc = W19A_E._m7_on_slice(v_tr, tr_st, m7_weights)
                if optimize_np:
                    v3a, _ = _eval_np(np3a_recs, tr_3a, "3a", in_lut, prm)
                    v3b, _ = _eval_np(np3b_recs, tr_3b, "3b", in_lut, prm)
                    c12 = sum(
                        float(m7_weights[st_g]) * float(v_tr[tr_st == st_g].mean())
                        for st_g in ("Class1_twins", "Class2A_coconut", "Class2B_unannot")
                        if (tr_st == st_g).any()
                    )
                    sc_np = (
                        c12
                        + float(m7_weights["Class3A_1hop"]) * W19A_E._bal_np_on_slice(v3a, c_3a[tr_3a])
                        + float(m7_weights["Class3B_cluster"]) * W19A_E._bal_np_on_slice(v3b, c_3b[tr_3b])
                    )
                    sc = 0.5 * sc + 0.5 * sc_np
                if sc > best_val:
                    best_val, best_i = sc, gi
            best_prm = dict(grid[best_i])
        picked[f] = best_prm

        out_lut = out_luts[f]
        m_te, r1_te, dt = _eval_obs(te_idx, out_lut, best_prm)
        cmrr[te_idx] = m_te
        cr1[te_idx] = r1_te
        for k in agg_d:
            agg_d[k] += dt[k]
        m3a, d3a_f = _eval_np(np3a_recs, te_3a, "3a", out_lut, best_prm)
        np3a_mrr[te_3a] = m3a
        for k in d3a:
            d3a[k] += d3a_f[k]
        m3b, d3b_f = _eval_np(np3b_recs, te_3b, "3b", out_lut, best_prm)
        np3b_mrr[te_3b] = m3b
        for k in d3b:
            d3b[k] += d3b_f[k]

    canon_summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights, n_boot=n_boot)
    if mode == "keep1_tiered":
        assert canon_summ["H_top1_overall"] == 0.0, f"KEEP1 H_top1 violation: {canon_summ['H_top1_overall']}!"

    np3a_res = _summarize_np3(np3a_mrr, np3a_recs, c_3a, d3a)
    np3b_res = _summarize_np3(np3b_mrr, np3b_recs, c_3b, d3b)
    np_matched = W19A_E._compute_np_matched_m7(canon_summ, bd["base_canon_by_st"], np3a_res, np3b_res, m7_weights)
    m7 = canon_summ["m7_probes"]
    bs = canon_summ["by_stratum"]
    return {
        "summary": {
            "picked_by_fold": picked,
            "canon_m7": round(float(m7["mean_cand"]), 5),
            "canon_delta_vs_base": round(float(m7["delta"]), 5),
            "canon_ci95_vs_base": [round(float(m7["ci_lo"]), 5), round(float(m7["ci_hi"]), 5)],
            "strata_deltas_vs_base": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
            "enveda_delta_vs_base": round(float(canon_summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
            "timsbench_delta_vs_base": round(float(canon_summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
            "h_top1": round(float(canon_summ["H_top1_overall"]), 6),
            "h_top1_count": int(canon_summ["H_top1_count"]),
            "np_bal_m7": np_matched["variants"]["balanced_np"]["m7_cand"],
            "np_bal_delta_vs_base": np_matched["variants"]["balanced_np"]["delta_vs_base"],
            "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
            "np_pool637_delta_vs_base": np_matched["variants"]["pooled_np_637"]["delta_vs_base"],
            "np_enveda_delta_vs_base": np_matched["variants"]["enveda_np"]["delta_vs_base"],
            "np_timsbench_delta_vs_base": np_matched["variants"]["timsbench_np"]["delta_vs_base"],
            "np3a_bal_cand": np3a_res["balanced_cand_mrr"],
            "np3b_bal_cand": np3b_res["balanced_cand_mrr"],
            "np3a_n_empty_db_lists": int(np3a_res["n_empty_db_lists"]),
            "np3b_n_empty_db_lists": int(np3b_res["n_empty_db_lists"]),
            "np3a_by_cohort": np3a_res["by_cohort"],
            "np3b_by_cohort": np3b_res["by_cohort"],
            "diagnostics": agg_d,
            "np3_diag": {"3a": d3a, "3b": d3b},
        },
        "_arrays": {"cmrr": cmrr, "cr1": cr1, "np3a": np3a_mrr, "np3b": np3b_mrr},
    }


def _paired_vs_w19a(
    cand_arr: Mapping[str, np.ndarray],
    ref_arr: Mapping[str, np.ndarray],
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    m7_weights: Mapping[str, float],
    *,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Direct head-to-head cluster-paired delta & 95% CI vs `w19a_0501_mass_vnp` / `w19a_w18e_mass_vnp`."""
    summ = PU.summarize_coupled_vs_baseline(
        cand_arr["cmrr"], ref_arr["cmrr"], cand_arr["cr1"], ref_arr["cr1"], obs, m7_weights, n_boot=n_boot
    )
    m7 = summ["m7_probes"]
    bs = summ["by_stratum"]
    # Real 637-NP molecule-paired deltas (3A & 3B, balanced & pooled)
    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]
    c3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)
    d3a = cand_arr["np3a"] - ref_arr["np3a"]
    d3b = cand_arr["np3b"] - ref_arr["np3b"]
    bal_3a = float(np.mean([d3a[c3a == ck].mean() for ck in W19A_E.NP_COHORTS]))
    bal_3b = float(np.mean([d3b[c3b == ck].mean() for ck in W19A_E.NP_COHORTS]))
    c12_d = sum(float(m7_weights[st]) * float(bs[st]["delta"]) for st in ("Class1_twins", "Class2A_coconut", "Class2B_unannot"))
    np_bal_d = c12_d + float(m7_weights["Class3A_1hop"]) * bal_3a + float(m7_weights["Class3B_cluster"]) * bal_3b
    np_pool_d = c12_d + float(m7_weights["Class3A_1hop"]) * float(d3a.mean()) + float(m7_weights["Class3B_cluster"]) * float(d3b.mean())
    return {
        "canon_delta_vs_w19a": round(float(m7["delta"]), 5),
        "canon_ci95_vs_w19a": [round(float(m7["ci_lo"]), 5), round(float(m7["ci_hi"]), 5)],
        "strata_deltas_vs_w19a": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
        "enveda_delta_vs_w19a": round(float(summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
        "timsbench_delta_vs_w19a": round(float(summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
        "np_bal_delta_vs_w19a": round(float(np_bal_d), 5),
        "np_pool637_delta_vs_w19a": round(float(np_pool_d), 5),
        "np3a_bal_delta_vs_w19a": round(float(bal_3a), 5),
        "np3b_bal_delta_vs_w19a": round(float(bal_3b), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--neural-parquet", type=Path, default=WORK_DIR / "top25_neural_scores_dev23.parquet")
    ap.add_argument("--delta-parquet", type=Path, default=WORK_DIR / "delta_pointwise_scores.parquet")
    ap.add_argument("--anacross-parquet", type=Path, default=WORK_DIR / "full_top25_anacross_scores.parquet")
    ap.add_argument("--w19a-neural-cache", type=Path, default=WORK_DIR / "w19a_top50_neural_scores_dev23.parquet")
    ap.add_argument("--w19a-top50", type=Path, default=WORK_DIR / "w19a_top50_candidates_dev23.parquet")
    ap.add_argument("--dry-run-synthetic", action="store_true", default=False)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    queries_df = pd.read_parquet(WORK_DIR / "queries_dev23.parquet").sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    pack_manifest = json.loads((PACK_DIR / "pack_manifest.json").read_text(encoding="utf-8"))
    include_5b = bool(pack_manifest.get("include_5b_in_delta_pass", False))

    w19a_top50 = pd.read_parquet(args.w19a_top50)
    w19a_top25 = w19a_top50[w19a_top50["rank"].astype(int) <= 25].copy().reset_index(drop=True)
    w19a_neural_raw = pd.read_parquet(args.w19a_neural_cache)
    top25_4a = pd.read_parquet(WORK_DIR / "top25_4a_dev23.parquet")
    top25_5b = pd.read_parquet(WORK_DIR / "top25_5b_dev23.parquet") if include_5b else None

    if args.dry_run_synthetic:
        log("[DRY-RUN SYNTHETIC] Reusing REAL W19A scores on cached rows + synthetic scores on net-new rows (0 CU)...")
        full_pairs = pd.read_parquet(PACK_DIR / "full_top25_pairs.parquet")
        union_meta = pd.concat([top25_4a, top25_5b], ignore_index=True) if include_5b and top25_5b is not None else top25_4a
        w20c_neural_raw = _make_hybrid_synthetic_neural(full_pairs, w19a_neural_raw, union_meta)
        n_boot = min(200, int(args.n_boot))
        out_p = args.out_json or (RES_DIR / "phase2_coupled_boardsim_dryrun.json")
    else:
        if not args.neural_parquet.is_file():
            if args.delta_parquet.is_file() and args.anacross_parquet.is_file():
                log("Auto-merging verified T4 delta scores + W19A cache via verify_and_merge_scores()...")
                P2S.verify_and_merge_scores(
                    PACK_DIR, args.delta_parquet, args.anacross_parquet, args.w19a_neural_cache, args.neural_parquet
                )
            else:
                raise FileNotFoundError(
                    f"Missing merged {args.neural_parquet} (and delta {args.delta_parquet}). "
                    "Run Colab T4 scoring or pass --dry-run-synthetic for 0-CU check."
                )
        w20c_neural_raw = pd.read_parquet(args.neural_parquet)
        n_boot = int(args.n_boot)
        out_p = args.out_json or (RES_DIR / "phase2_coupled_boardsim_report.json")

    log("Building exact DB shortlist neural anchors (sp_cv2_fiora + exact DB scale stats)...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]

    w19a_neural = _attach_db_aligned_score(w19a_neural_raw, anchors, cv2_cfg)
    w20c_neural = _attach_db_aligned_score(w20c_neural_raw, anchors, cv2_cfg)

    # Build strict nested 5-fold OOF & regime-blind LUTs for w19a, w20c_4a, and (if included) w20c_5b
    systems: dict[str, dict[str, Any]] = {}
    sys_specs: list[tuple[str, pd.DataFrame, pd.DataFrame, list[str]]] = [
        ("w19a", w19a_top25, w19a_neural, W19A_FEAT_COLS),
        ("w20c_4a", top25_4a, w20c_neural, W20C_4A_FEAT_COLS),
    ]
    if include_5b and top25_5b is not None:
        sys_specs.append(("w20c_5b", top25_5b, w20c_neural, W20C_5B_FEAT_COLS))

    standalone_all: dict[str, Any] = {}
    for sname, cdf, ndf, fcols in sys_specs:
        log(f"Fitting strict nested 5-fold OOF & regime-blind Stage-2 reranker for `{sname}`...")
        sinfo = _build_system_luts(sname, cdf, ndf, queries_df, fcols, uniq_folds)
        systems[sname] = sinfo
        standalone_all[sname] = {
            "feat_cols": fcols,
            "weights_cond": sinfo["weights_cond"],
            "weights_regime_blind_base": sinfo["weights_regime_blind_base"],
            "nested_cond_oof": sinfo["nested_cond_oof"]["standalone"],
            "regime_blind_oof": sinfo["regime_blind_oof"]["standalone"],
        }
        for proto in ("nested_cond_oof", "regime_blind_oof"):
            s3a = sinfo[proto]["standalone"]["3a"]
            s3b = sinfo[proto]["standalone"]["3b"]
            log(
                f"  [{sname:7s} | {proto:16s}] "
                f"3A: ALL={s3a['overall_dev_2_3']['mrr_at_25']:.4f} NP637={s3a['np_637_pooled']['mrr_at_25']:.4f} "
                f"(Ev={s3a['enveda_natural_products']['mrr_at_25']:.4f} TB={s3a['timsbench_plant_standards']['mrr_at_25']:.4f} "
                f"COCO={s3a['gnps_timstof_coconut']['mrr_at_25']:.4f} Ana={s3a['gnps_timstof_np_analog']['mrr_at_25']:.4f}) | "
                f"3B: ALL={s3b['overall_dev_2_3']['mrr_at_25']:.4f} NP637={s3b['np_637_pooled']['mrr_at_25']:.4f} "
                f"(Ev={s3b['enveda_natural_products']['mrr_at_25']:.4f} TB={s3b['timsbench_plant_standards']['mrr_at_25']:.4f} "
                f"COCO={s3b['gnps_timstof_coconut']['mrr_at_25']:.4f} Ana={s3b['gnps_timstof_np_analog']['mrr_at_25']:.4f})"
            )

    # Load exact boardsim_ac dev_2_3 & real 637-NP Class 3A/3B baseline caches
    bs_path = _ensure_local_baseline_cache("boardsim_baselines_cache.json")
    np_path = _ensure_local_baseline_cache("np_class3_baselines_cache.json")
    bs = PU.capture_boardsim_baselines(cache_path=bs_path, log=log)
    np_bs = PU.capture_np_class3_baselines(cache_path=np_path, log=log)
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)

    base_data: dict[str, dict[str, Any]] = {}
    empty_db_audit: dict[str, dict[str, int]] = {}
    for bname in ("base_0501", "base_w18e"):
        arm_rows = bs["arms"][bname]
        base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
        base_r1 = np.array(
            [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)],
            dtype=bool,
        )
        db_vec_obs = [
            [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
            for o, r in zip(obs, arm_rows)
        ]
        np_c3 = W19A_E.build_real_np_class3_records(np_bs, bname, key_to_cv2, db_max_cv2)
        for st_key in ("np_3a", "np_3b"):
            for rec in np_c3[st_key]:
                k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
                rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
                rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
                rec["truth_set"] = frozenset(rec["truth_keys"])
        empty_db_audit[bname] = {
            "boardsim_obs_n_empty_db_lists": int(sum(1 for r in arm_rows if len(r["top25_keys"]) == 0)),
            "np3a_n_empty_db_lists": int(sum(1 for r in np_c3["np_3a"] if len(r["top25_keys"]) == 0)),
            "np3b_n_empty_db_lists": int(sum(1 for r in np_c3["np_3b"] if len(r["top25_keys"]) == 0)),
        }
        assert empty_db_audit[bname]["np3a_n_empty_db_lists"] == 0 and empty_db_audit[bname]["np3b_n_empty_db_lists"] == 0
        base_data[bname] = {
            "arm_rows": arm_rows,
            "base_mrr": base_mrr,
            "base_r1": base_r1,
            "db_vec_obs": db_vec_obs,
            "np_c3": np_c3,
            "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
        }

    # Exact policy grids requested
    k1_ref_prm = {"k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "k_tail": 0, "r_tail": 4, "r_tail_max": 12, "tau_tail": 99.0}
    tail_oof_grid = [dict(k1_ref_prm)] + [
        {**k1_ref_prm, "k_tail": kt, "r_tail": rt, "r_tail_max": 12, "tau_tail": tt}
        for kt in (2, 4, 6)
        for rt in (4, 5, 6)
        for tt in (2.0, 1.5, 1.0, 0.5)
    ]
    r1_oof_grid = [
        {"tau1": t1, "ps1_min": pm, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0}
        for t1 in TAU_R1_GRID
        for pm in PS_MIN_GRID
    ]

    policy_specs: list[tuple[str, str, list[dict[str, Any]], str, bool, str]] = [
        # (policy_name, mode, grid, neural_key, optimize_np, stage2_proto)
        ("k1_r2r3_t30_k25", "keep1_tiered", [dict(k1_ref_prm)], "s_neural_virt", False, "nested_cond_oof"),
        ("k1_r2r3_t30_k25__regime_blind", "keep1_tiered", [dict(k1_ref_prm)], "s_neural_virt", False, "regime_blind_oof"),
        ("k1_r2r3_t30_k25_plus_T6_tail_fix15", "keep1_tiered", [{**k1_ref_prm, "k_tail": 6, "r_tail": 4, "r_tail_max": 12, "tau_tail": 1.5}], "s_neural_virt", False, "nested_cond_oof"),
        ("k1_r2r3_t30_k25_plus_T6_tail_fix20", "keep1_tiered", [{**k1_ref_prm, "k_tail": 6, "r_tail": 4, "r_tail_max": 12, "tau_tail": 2.0}], "s_neural_virt", False, "nested_cond_oof"),
        ("k1_r2r3_t30_k25_plus_T6_tail_oof", "keep1_tiered", tail_oof_grid, "s_neural_virt", False, "nested_cond_oof"),
        ("k1_r2r3_t30_k25_plus_T6_tail_np_oof", "keep1_tiered", tail_oof_grid, "s_neural_virt", True, "nested_cond_oof"),
        ("cal_rank1_diag_t3.0", "cal_rank1", [{"tau1": 3.0, "ps1_min": 0.30, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0}], "s_neural_virt", False, "nested_cond_oof"),
        ("cal_rank1_diag_t4.0", "cal_rank1", [{"tau1": 4.0, "ps1_min": 0.30, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0}], "s_neural_virt", False, "nested_cond_oof"),
        ("cal_rank1_diag_t5.0", "cal_rank1", [{"tau1": 5.0, "ps1_min": 0.30, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0}], "s_neural_virt", False, "nested_cond_oof"),
        ("cal_rank1_diag_oof", "cal_rank1", r1_oof_grid, "s_neural_virt", False, "nested_cond_oof"),
        ("cal_rank1_diag_np_oof", "cal_rank1", r1_oof_grid, "s_neural_virt", True, "nested_cond_oof"),
    ]

    coupled_report: dict[str, Any] = {}
    for bname in ("base_0501", "base_w18e"):
        bd = base_data[bname]
        coupled_report[bname] = {}
        log(f"\n=== Coupled Strict Nested-OOF Evaluation on `{bname}` ===")

        # Always evaluate `w19a` first so every `w20c` policy gets exact paired deltas vs `w19a`!
        w19a_arrays_by_pol: dict[str, dict[str, np.ndarray]] = {}
        for sname in systems:
            coupled_report[bname][sname] = {}
            for pname, pmode, grid, nkey, opt_np, proto in policy_specs:
                luts = systems[sname][proto]
                ev = eval_policy_grid_nested_oof(
                    pmode, grid, obs, bd, luts["in_luts"], luts["out_luts"], m7_weights,
                    neural_key=nkey, optimize_np=opt_np, n_boot=n_boot,
                )
                entry = dict(ev["summary"])
                if sname == "w19a":
                    w19a_arrays_by_pol[pname] = ev["_arrays"]
                else:
                    # Paired comparison vs BOTH matching-policy w19a AND shipped w19a (`k1_r2r3_t30_k25`)!
                    entry["vs_w19a_same_policy"] = _paired_vs_w19a(
                        ev["_arrays"], w19a_arrays_by_pol[pname], obs, bd, m7_weights, n_boot=n_boot
                    )
                    entry["vs_w19a_shipped_k1"] = _paired_vs_w19a(
                        ev["_arrays"], w19a_arrays_by_pol["k1_r2r3_t30_k25"], obs, bd, m7_weights, n_boot=n_boot
                    )
                coupled_report[bname][sname][pname] = entry

                vs_str = ""
                if sname != "w19a":
                    v19 = entry["vs_w19a_shipped_k1"]
                    vs_str = f" | vs_w19a_k1: canon={v19['canon_delta_vs_w19a']:+.5f} {v19['canon_ci95_vs_w19a']} NPbal={v19['np_bal_delta_vs_w19a']:+.5f}"
                log(
                    f"  [{sname:7s}] {pname:35s} | canon={entry['canon_m7']:.5f} ({entry['canon_delta_vs_base']:+.5f}) "
                    f"| NPbal={entry['np_bal_delta_vs_base']:+.5f} NP637={entry['np_pool637_delta_vs_base']:+.5f} "
                    f"| Ev={entry['enveda_delta_vs_base']:+.4f} TB={entry['timsbench_delta_vs_base']:+.4f} H1={entry['h_top1']:.4f}{vs_str}"
                )

    report = {
        "schema_version": "w20c_phase2_coupled_boardsim/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run_synthetic": bool(args.dry_run_synthetic),
        "include_5b": include_5b,
        "strict_nested_oof": True,
        "fold_split_protocol": "canonical_5fold_matching_w19a_with_cluster_paired_bootstrap_ci",
        "exp1_batch_source": str(pack_manifest.get("exp1_batch_source", "exp1_noref_dataset3_top3")),
        "n_empty_db_lists": empty_db_audit,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "systems_evaluated": list(systems.keys()),
        "standalone_phase2": standalone_all,
        "coupled_boardsim": coupled_report,
        "total_seconds": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved {out_p} in {report['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
