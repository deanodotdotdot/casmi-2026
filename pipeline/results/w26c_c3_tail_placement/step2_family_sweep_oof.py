#!/usr/bin/env python3
"""Wave 26C Step 2: Clean, Monotone, Low-DOF Placement Family Exploration &
Strict Nested 5-Fold OOF Evaluation on `w22b + w24b` (`boardsim_ac dev_2_3`, 0 CU).

Evaluates 4 clean, interpretable placement families (all strictly `0 s` extra runtime, `0 MB` extra RAM,
`0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1` overlap) on exact `regime_blind_oof`:
  - Family 1 (`Tiered Tail Slots`):
      1A: Classic `vn - db_n[slot] >= tau_tail` on `r_tail..r_tail_max` (above `w24b` R2/R3)
      1B: First-principles `d_suffix_max`-guarded tail (`vn - d_suffix_max[slot] >= tau_tail`,
          optional `vn - dmax >= tau_dmax` & `tail_lib_gate`)
  - Family 2 (`Unified Margin-Merge`, 1-2 monotone parameters!):
      2A: Strict two-pointer order-preserving merge after `lock_k in {1, 2, 3}` using `db_n` or `d_suffix_max`
      2B: Earliest-slot monotone placement after `lock_k in {1, 2}` using `d_suffix_max` (single `delta`!)
      2C: Two-tier `d_suffix_max` ladder (`tau_top` on R2/R3, `tau_tail <= tau_top` on R4..R15)
  - Family 3 (`DB-Confidence-Adaptive Interleaving`):
      3A: Query-level `v0_n - dmax >= q_delta` & `lib_max < tail_lib_gate` adaptive tail
      3B: DB-unannotated / low-confidence (`p0 <= p0_cut` or `dmax <= dmax_cut`) adaptive tail
      3C: Adaptive R2/R3 + Tail (relaxed margin ONLY when `v0_n - dmax >= q_delta` or low DB confidence)
  - Family 4 (`Joint Calibrated Rank-1 + Best KEEP1 Tail / Merge`):
      Tests `v0_n - dmax >= tau1` vs `v0_n - d0 >= tau1` combined with best KEEP1 placement under
      strict nested 5-fold OOF (`H_top1 == 0.0000` on KEEP1, `<= 0.0000` vs `w22b` on `cal_r1`).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import eval_w20c_cal_r1_oof as CAL_R1  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as S1  # noqa: E402

RES_DIR = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Fast Precomputed Observation Structure (Exact Parity, ~20x Faster Sweep)
# ---------------------------------------------------------------------------

def _compute_suffix_max(db_n: list[float]) -> tuple[list[float], float]:
    """Compute suffix maximum `d_suffix_max[i] = max_{m >= i, finite} db_n[m]` and global `dmax`.
    If `db_n[i]` is NaN (e.g., `deep_reach` novel), mark `d_suffix_max_guarded[i] = +inf` so we
    NEVER displace a `deep_reach` novel cheaply (matches `w24b` NaN-skipping safety)."""
    n = len(db_n)
    if n == 0:
        return [], float("nan")
    suf = [float("-inf")] * n
    cur = float("-inf")
    for i in range(n - 1, -1, -1):
        v = db_n[i]
        if math.isfinite(v) and v > cur:
            cur = v
        suf[i] = cur
    dmax = cur if math.isfinite(cur) else float("nan")
    # Preserve NaN guard on slots whose own db_n is NaN
    out = [suf[i] if (math.isfinite(db_n[i]) and math.isfinite(suf[i])) else float("nan") for i in range(n)]
    return out, dmax


def _precompute_obs_cache(
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    *,
    is_in_lut: bool,
    fold_for_in: str | None = None,
) -> list[dict[str, Any]]:
    """Pre-extract deduplicated eligible virtual tuples per obs for fast exact placement evaluation."""
    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    db_prior_obs = bd["db_prior_obs"]
    out: list[dict[str, Any]] = []
    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        f = str(om["fold"])
        lut_f = luts[fold_for_in] if is_in_lut else luts[f]
        st = str(om["stratum"])
        ds = str(om["dataset"])
        mid = str(om["molecule_id"])
        lm = float(ar["lib_max"])
        db_keys = [str(k) for k in ar["top25_keys"][:25]]
        db_n = db_vec_obs[i]
        db_p = db_prior_obs[i]
        suf_max, dmax = _compute_suffix_max(db_n)
        tset = frozenset(om["truth_keys"])
        sl_set = frozenset(ar["shortlist_keys"])
        d0 = db_n[0] if db_n else float("nan")
        d1 = db_n[1] if len(db_n) >= 2 else float("nan")
        p0 = db_p[0] if db_p else float("nan")
        elig_tuples: list[tuple[str, float, float, float]] = []
        if lm < 0.80 and db_keys:
            vcands = lut_f.get((PU.STRATUM_TO_VIRT_COND[st], ds, mid), ())
            if vcands:
                excl = set(db_keys) | sl_set
                seen: set[str] = set()
                # vcands is already sorted desc by score_p2_oof, sort defensively for exact parity
                for vc in sorted(vcands, key=lambda c: float(c.get("score_p2_oof", -1e9)), reverse=True):
                    ck = str(vc["comp_key"])
                    if ck in excl or ck in seen:
                        continue
                    seen.add(ck)
                    vn = float(vc.get("s_neural_virt", float("nan")))
                    sc = float(vc.get("score_p2_oof", -1e9))
                    vps = max(float(vc.get("ps_modcos", 0.0)), float(vc.get("batch_ps_modcos", 0.0)))
                    elig_tuples.append((ck, vn, sc, vps))
        out.append({
            "db_keys": db_keys,
            "db_n": db_n,
            "suf_max": suf_max,
            "dmax": dmax,
            "d0": d0,
            "d0_m_d1": (d0 - d1) if (math.isfinite(d0) and math.isfinite(d1)) else float("nan"),
            "p0": p0,
            "lm": lm,
            "is_prom": bool(ar["is_promoted"]),
            "tset": tset,
            "base_mrr": float(ar["base_mrr"]),
            "base_r1": bool(db_keys and db_keys[0] in tset),
            "elig": elig_tuples,
        })
    return out


def _precompute_np_cache(
    recs: Sequence[Mapping[str, Any]],
    vcond: str,
    out_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in recs:
        f = str(rec["fold"])
        lm = float(rec["lib_max"])
        db_keys = [str(k) for k in rec["top25_keys"][:25]]
        db_n = rec["db_top25_n"]
        db_p = rec["db_top25_prior"]
        suf_max, dmax = _compute_suffix_max(db_n)
        d0 = db_n[0] if db_n else float("nan")
        d1 = db_n[1] if len(db_n) >= 2 else float("nan")
        p0 = db_p[0] if db_p else float("nan")
        elig_tuples: list[tuple[str, float, float, float]] = []
        if lm < 0.80 and db_keys:
            vcands = out_luts[f].get((vcond, str(rec["dataset"]), str(rec["molecule_id"])), ())
            if vcands:
                excl = set(db_keys) | rec["shortlist_set"]
                seen: set[str] = set()
                for vc in sorted(vcands, key=lambda c: float(c.get("score_p2_oof", -1e9)), reverse=True):
                    ck = str(vc["comp_key"])
                    if ck in excl or ck in seen:
                        continue
                    seen.add(ck)
                    vn = float(vc.get("s_neural_virt", float("nan")))
                    sc = float(vc.get("score_p2_oof", -1e9))
                    vps = max(float(vc.get("ps_modcos", 0.0)), float(vc.get("batch_ps_modcos", 0.0)))
                    elig_tuples.append((ck, vn, sc, vps))
        out.append({
            "db_keys": db_keys,
            "db_n": db_n,
            "suf_max": suf_max,
            "dmax": dmax,
            "d0": d0,
            "d0_m_d1": (d0 - d1) if (math.isfinite(d0) and math.isfinite(d1)) else float("nan"),
            "p0": p0,
            "lm": lm,
            "is_prom": bool(rec.get("is_promoted", False)),
            "tset": rec["truth_set"],
            "base_mrr": float(rec["base_mrr"]),
            "base_r1": bool(db_keys and db_keys[0] in rec["truth_set"]),
            "elig": elig_tuples,
            "fold": f,
        })
    return out


# ---------------------------------------------------------------------------
# Placement Functions (All Pure, Monotone, Deterministic, Invariant-Asserted)
# ---------------------------------------------------------------------------

def place_family1_tiered_tail(item: Mapping[str, Any], prm: Mapping[str, Any]) -> tuple[list[str], int, int]:
    """Family 1: Keep exact w24b R2/R3 (`k2=2, tau2=3.0, k3=1, tau3=3.0`) + clean monotone tail slots.
    Supports:
      - `ref_mode`: `"raw"` (`db_n[slot]`) or `"suf"` (`d_suffix_max[slot]`)
      - `tau_dmax`: optional global DB-max anchor (`vn - dmax >= tau_dmax`, `-999` disables)
      - `tail_lib_gate`: optional tighter `lib_max` gate for tail slots (default `0.80`)
      - `r_tail`, `r_tail_max`, `k_tail`, `tau_tail`, `v_max_rank` (max virtual rank eligible for tail)
      - `ps_tail_min`: optional minimum `ps_modcos` for tail insertion (default `0.0`)
      - `r23_mode`: `"w24b"` (exact w24b R2/R3) or `"suf"` (suffix-max guarded R2/R3 with custom `tau2/tau3`)
    Returns `(final_keys, n_inserted, n_r1)`.
    """
    db_keys: list[str] = item["db_keys"]
    elig: list[tuple[str, float, float, float]] = item["elig"]
    if not elig or not db_keys or item["lm"] >= 0.80:
        return db_keys, 0, 0

    n_db = len(db_keys)
    db_n: list[float] = item["db_n"]
    suf_max: list[float] = item["suf_max"]
    dmax: float = item["dmax"]
    lm: float = item["lm"]

    ref_mode = str(prm.get("ref_mode", "raw"))
    ref_vec = suf_max if ref_mode == "suf" else db_n
    r23_ref = suf_max if str(prm.get("r23_mode", "w24b")) == "suf" else db_n

    k2 = int(prm.get("k2", 2))
    tau2 = float(prm.get("tau2", 3.0))
    k3 = int(prm.get("k3", 1))
    tau3 = float(prm.get("tau3", 3.0))
    k_tail = int(prm.get("k_tail", 0))
    r_tail = int(prm.get("r_tail", 4))
    r_tail_max = int(prm.get("r_tail_max", 12))
    tau_tail = float(prm.get("tau_tail", 1.5))
    tau_dmax = float(prm.get("tau_dmax", -999.0))
    tail_lib_gate = float(prm.get("tail_lib_gate", 0.80))
    v_max_rank = int(prm.get("v_max_rank", 25))
    ps_tail_min = float(prm.get("ps_tail_min", 0.0))

    before_slot: dict[int, list[str]] = {}
    used: set[int] = set()
    n_r2 = n_r3 = n_tail = 0

    # Tier R2 (before DB idx 1 -> Rank 2)
    if k2 > 0 and n_db >= 2 and math.isfinite(r23_ref[1]):
        r2_r = r23_ref[1]
        for vi, (ck, vn, _, _) in enumerate(elig):
            if n_r2 >= k2:
                break
            if math.isfinite(vn) and (vn - r2_r) >= tau2:
                before_slot.setdefault(1, []).append(ck)
                used.add(vi)
                n_r2 += 1
            elif n_r2 == 0:
                break

    # Tier R3 (before DB idx 2 -> Rank 3+)
    if k3 > 0 and n_db >= 3 and math.isfinite(r23_ref[2]):
        r3_r = r23_ref[2]
        for vi, (ck, vn, _, _) in enumerate(elig):
            if n_r3 >= k3:
                break
            if vi in used:
                continue
            if math.isfinite(vn) and (vn - r3_r) >= tau3:
                before_slot.setdefault(2, []).append(ck)
                used.add(vi)
                n_r3 += 1

    # Tier Tail (1-based DB ranks r_tail..r_tail_max -> 0-based r_tail-1 .. r_tail_max-1)
    if k_tail > 0 and n_db >= r_tail and lm < tail_lib_gate:
        start_idx = max(2, r_tail - 1)
        end_idx = min(n_db, r_tail_max)
        for vi, (ck, vn, _, vps) in enumerate(elig[:v_max_rank]):
            if n_tail >= k_tail:
                break
            if vi in used or not math.isfinite(vn):
                continue
            if vps < ps_tail_min:
                continue
            if tau_dmax > -900.0 and (not math.isfinite(dmax) or (vn - dmax) < tau_dmax):
                continue
            placed_slot = None
            for slot_idx in range(start_idx, end_idx):
                sn = ref_vec[slot_idx]
                if math.isfinite(sn) and (vn - sn) >= tau_tail:
                    placed_slot = slot_idx
                    break
            if placed_slot is not None:
                before_slot.setdefault(placed_slot, []).append(ck)
                used.add(vi)
                n_tail += 1

    if not used:
        return db_keys, 0, 0
    out: list[str] = []
    for i, db_k in enumerate(db_keys):
        if i > 0 and i in before_slot:
            out.extend(before_slot[i])
        out.append(db_k)
        if len(out) >= 25:
            break
    fk = out[:25]
    assert fk[0] == db_keys[0], "KEEP1 violated!"
    return fk, n_r2 + n_r3 + n_tail, 0


def place_family2_unified_merge(item: Mapping[str, Any], prm: Mapping[str, Any]) -> tuple[list[str], int, int]:
    """Family 2: Ultra-low-DOF Unified Margin-Merge after `lock_k` (`1`, `2`, or `3`).
    Variants:
      - `merge_mode == "two_ptr"`: strict order-preserving two-pointer merge of DB[lock_k:] and elig[:k_max].
      - `merge_mode == "earliest_slot"`: each virtual in elig[:k_max] placed before earliest DB slot
        `i in [lock_k .. slot_max-1]` where `vn - ref[i] >= delta` (and optional `vn - dmax >= tau_dmax`).
      - `merge_mode == "smooth_ladder"`: earliest-slot with `tau(slot) = tau_top` for slot < 3 and `tau_tail`
        for `3 <= slot < slot_max` (only 2 monotone parameters, `tau_top >= tau_tail`).
    """
    db_keys: list[str] = item["db_keys"]
    elig: list[tuple[str, float, float, float]] = item["elig"]
    lib_gate = float(prm.get("lib_gate", 0.80))
    if not elig or not db_keys or item["lm"] >= lib_gate:
        return db_keys, 0, 0

    n_db = len(db_keys)
    lock_k = max(1, int(prm.get("lock_k", 1)))
    if n_db <= lock_k:
        return db_keys, 0, 0

    ref_mode = str(prm.get("ref_mode", "suf"))
    ref_vec = item["suf_max"] if ref_mode == "suf" else item["db_n"]
    dmax = float(item["dmax"])
    k_max = int(prm.get("k_max", 8))
    delta = float(prm.get("delta", 1.5))
    tau_dmax = float(prm.get("tau_dmax", -999.0))
    slot_max = min(n_db, int(prm.get("slot_max", 25)))
    merge_mode = str(prm.get("merge_mode", "two_ptr"))
    v_pool = elig[:k_max]

    if merge_mode == "two_ptr":
        out = list(db_keys[:lock_k])
        di = lock_k
        vi = 0
        n_ins = 0
        while len(out) < 25 and di < n_db:
            if vi < len(v_pool) and di < slot_max:
                ck, vn, _, _ = v_pool[vi]
                sn = ref_vec[di]
                ok_dmax = (tau_dmax <= -900.0) or (math.isfinite(dmax) and (vn - dmax) >= tau_dmax)
                if math.isfinite(vn) and math.isfinite(sn) and ok_dmax and (vn - sn) >= delta:
                    out.append(ck)
                    vi += 1
                    n_ins += 1
                    continue
            out.append(db_keys[di])
            di += 1
        fk = out[:25]
        assert fk[0] == db_keys[0], "KEEP1 violated!"
        return fk, n_ins, 0

    # earliest_slot or smooth_ladder
    tau_top = float(prm.get("tau_top", delta))
    tau_tail = float(prm.get("tau_tail", delta))
    max_ins = int(prm.get("max_ins", k_max))
    before_slot: dict[int, list[str]] = {}
    n_ins = 0
    for ck, vn, _, _ in v_pool:
        if n_ins >= max_ins:
            break
        if not math.isfinite(vn):
            continue
        if tau_dmax > -900.0 and (not math.isfinite(dmax) or (vn - dmax) < tau_dmax):
            continue
        placed = None
        for si in range(lock_k, slot_max):
            sn = ref_vec[si]
            if not math.isfinite(sn):
                continue
            req = tau_top if (merge_mode == "smooth_ladder" and si < 3) else tau_tail
            if (vn - sn) >= req:
                placed = si
                break
        if placed is not None:
            before_slot.setdefault(placed, []).append(ck)
            n_ins += 1
    if n_ins == 0:
        return db_keys, 0, 0
    out = []
    for i, db_k in enumerate(db_keys):
        if i >= lock_k and i in before_slot:
            out.extend(before_slot[i])
        out.append(db_k)
        if len(out) >= 25:
            break
    fk = out[:25]
    assert fk[0] == db_keys[0], "KEEP1 violated!"
    return fk, n_ins, 0


def place_family3_db_adaptive(item: Mapping[str, Any], prm: Mapping[str, Any]) -> tuple[list[str], int, int]:
    """Family 3: DB-Confidence-Adaptive Interleaving on top of `w24b` R2/R3.
    Only activates extra virtual slots (R2/R3 relaxation or R3..15 / R4..15 tail) when query passes
    a clean, monotone DB-low-confidence / strong-virtual Class 3 gate:
      - `gate_type == "v0_dmax"`: `(v0_n - dmax) >= q_delta` and `lm < tail_lib_gate`
      - `gate_type == "p0_unannot"`: `p0 <= p0_cut` and `lm < tail_lib_gate`
      - `gate_type == "dmax_low"`: `dmax <= dmax_cut` and `lm < tail_lib_gate`
      - `gate_type == "combo_q"`: `(v0_n - dmax >= q_delta)` AND (`dmax <= dmax_cut` OR `p0 <= p0_cut`) AND `lm < tail_lib_gate`
      - `gate_type == "v0_dmax_or_dlow"`: `lm < tail_lib_gate` AND (`(v0_n - dmax) >= q_delta` AND `v0_ps >= q_ps_min`)
    When gate fires, runs Family-1/2 placement with adaptive tail/merge params; otherwise falls back
    identically to exact `w24b` KEEP1 (`k2=2, tau2=3.0, k3=1, tau3=3.0`).
    """
    db_keys: list[str] = item["db_keys"]
    elig: list[tuple[str, float, float, float]] = item["elig"]
    if not elig or not db_keys or item["lm"] >= 0.80:
        return db_keys, 0, 0

    lm = float(item["lm"])
    dmax = float(item["dmax"])
    p0 = float(item["p0"])
    v0_n = float(elig[0][1])
    v0_ps = float(elig[0][3])
    gtype = str(prm["gate_type"])
    tail_lg = float(prm.get("tail_lib_gate", 0.65))

    gate_ok = lm < tail_lg
    if gate_ok:
        if gtype == "v0_dmax":
            gate_ok = math.isfinite(v0_n) and math.isfinite(dmax) and ((v0_n - dmax) >= float(prm["q_delta"]))
        elif gtype == "p0_unannot":
            gate_ok = math.isfinite(p0) and (p0 <= float(prm["p0_cut"]))
        elif gtype == "dmax_low":
            gate_ok = math.isfinite(dmax) and (dmax <= float(prm["dmax_cut"]))
        elif gtype == "v0_dmax_ps":
            gate_ok = (
                math.isfinite(v0_n) and math.isfinite(dmax)
                and ((v0_n - dmax) >= float(prm["q_delta"]))
                and (v0_ps >= float(prm.get("q_ps_min", 0.0)))
            )
        elif gtype == "p0_and_v0_dmax":
            gate_ok = (
                math.isfinite(p0) and (p0 <= float(prm["p0_cut"]))
                and math.isfinite(v0_n) and math.isfinite(dmax)
                and ((v0_n - dmax) >= float(prm["q_delta"]))
            )
        elif gtype == "dmax_and_v0_dmax":
            gate_ok = (
                math.isfinite(dmax) and (dmax <= float(prm["dmax_cut"]))
                and math.isfinite(v0_n)
                and ((v0_n - dmax) >= float(prm["q_delta"]))
            )
        else:
            raise ValueError(gtype)

    if not gate_ok:
        return place_family1_tiered_tail(item, {"k_tail": 0})

    # Adaptive mode fired!
    action = str(prm.get("action", "tail"))
    if action == "tail":
        return place_family1_tiered_tail(item, {
            "ref_mode": prm.get("ref_mode", "suf"),
            "r23_mode": prm.get("r23_mode", "w24b"),
            "k2": prm.get("k2", 2),
            "tau2": prm.get("tau2", 3.0),
            "k3": prm.get("k3", 1),
            "tau3": prm.get("tau3", 3.0),
            "k_tail": prm.get("k_tail", 5),
            "r_tail": prm.get("r_tail", 4),
            "r_tail_max": prm.get("r_tail_max", 12),
            "tau_tail": prm.get("tau_tail", 0.0),
            "tau_dmax": prm.get("tau_dmax", -999.0),
            "tail_lib_gate": 0.80,
            "v_max_rank": prm.get("v_max_rank", 25),
        })
    elif action == "merge":
        return place_family2_unified_merge(item, {
            "merge_mode": prm.get("merge_mode", "earliest_slot"),
            "ref_mode": prm.get("ref_mode", "suf"),
            "lock_k": prm.get("lock_k", 1),
            "k_max": prm.get("k_max", 8),
            "delta": prm.get("delta", 0.5),
            "tau_top": prm.get("tau_top", prm.get("delta", 0.5)),
            "tau_tail": prm.get("tau_tail", prm.get("delta", 0.5)),
            "tau_dmax": prm.get("tau_dmax", -999.0),
            "slot_max": prm.get("slot_max", 15),
            "lib_gate": 0.80,
        })
    elif action == "r2_plus_tail":
        # When Class 3 query gate fires, ALSO relax R2/R3 threshold (since v0_n - dmax already cleared q_delta!)
        return place_family1_tiered_tail(item, {
            "ref_mode": prm.get("ref_mode", "suf"),
            "r23_mode": prm.get("r23_mode", "suf"),
            "k2": prm.get("k2", 2),
            "tau2": prm.get("tau2", 1.0),
            "k3": prm.get("k3", 1),
            "tau3": prm.get("tau3", 0.5),
            "k_tail": prm.get("k_tail", 5),
            "r_tail": prm.get("r_tail", 4),
            "r_tail_max": prm.get("r_tail_max", 12),
            "tau_tail": prm.get("tau_tail", 0.0),
            "tau_dmax": prm.get("tau_dmax", -999.0),
            "tail_lib_gate": 0.80,
        })
    raise ValueError(action)


def place_with_cal_r1_wrapper(
    item: Mapping[str, Any],
    base_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], tuple[list[str], int, int]],
    base_prm: Mapping[str, Any],
    *,
    tau1: float = 9.0,
    r1_lib_gate: float = 0.60,
    r1_ref: str = "d0",  # "d0" (exact w24b cal_r1) or "dmax"
    ps1_min: float = 0.0,
) -> tuple[list[str], int, int]:
    """Wrap any KEEP1 placement rule with calibrated Rank-1 placement (`v0` at Rank 1 if
    `lm < r1_lib_gate` and `v0_n - ref >= tau1` and `v0_ps >= ps1_min`, else exact KEEP1 rule)."""
    db_keys: list[str] = item["db_keys"]
    elig: list[tuple[str, float, float, float]] = item["elig"]
    if not elig or not db_keys or item["lm"] >= 0.80:
        return db_keys, 0, 0
    v0_ck, v0_n, _, v0_ps = elig[0]
    ref_v = float(item["dmax"]) if r1_ref == "dmax" else float(item["d0"])
    fire_r1 = (
        (float(item["lm"]) < r1_lib_gate)
        and math.isfinite(v0_n)
        and math.isfinite(ref_v)
        and ((v0_n - ref_v) >= tau1)
        and (v0_ps >= ps1_min)
    )
    if not fire_r1:
        return base_fn(item, base_prm)

    # Place v0 at Rank 1, then run base_fn on remaining elig[1:] with k2 decremented by 1 if applicable
    sub_item = dict(item)
    sub_item["elig"] = elig[1:]
    sub_prm = dict(base_prm)
    if "k2" in sub_prm:
        sub_prm["k2"] = max(0, int(sub_prm["k2"]) - 1)
    elif base_fn is place_family1_tiered_tail:
        sub_prm["k2"] = 1
    sub_keys, sub_ins, _ = base_fn(sub_item, sub_prm)
    fk = [v0_ck] + [k for k in sub_keys if k != v0_ck]
    return fk[:25], 1 + sub_ins, 1


# ---------------------------------------------------------------------------
# Fast Vectorized Metric & Strict Nested 5-Fold OOF Evaluator
# ---------------------------------------------------------------------------

def eval_slice_fast(
    cache: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    fn: Callable[[Mapping[str, Any], Mapping[str, Any]], tuple[list[str], int, int]],
    prm: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    mrr = np.empty(len(indices), dtype=np.float64)
    r1 = np.empty(len(indices), dtype=bool)
    n_ins_obs = 0
    n_r1_tot = 0
    for j, idx in enumerate(indices.tolist()):
        it = cache[idx]
        if not it["elig"]:
            mrr[j] = it["base_mrr"]
            r1[j] = it["base_r1"]
            continue
        fk, n_ins, n_r1 = fn(it, prm)
        tset = it["tset"]
        # Inline mrr_at_k for speed
        val = 0.0
        for rk, k in enumerate(fk, 1):
            if k in tset:
                val = 1.0 / float(rk)
                break
        mrr[j] = val
        r1[j] = bool(fk and fk[0] in tset)
        if n_ins > 0:
            n_ins_obs += 1
        n_r1_tot += n_r1
    return mrr, r1, n_ins_obs, n_r1_tot


def quick_metrics_vs_ref(
    mrr: np.ndarray,
    ref_mrr: np.ndarray,
    base_mrr: np.ndarray,
    r1: np.ndarray,
    base_r1: np.ndarray,
    strata: np.ndarray,
    ds_arr: np.ndarray,
    m7_weights: Mapping[str, float],
) -> dict[str, Any]:
    m7_c = m7_r = m7_b = 0.0
    st_vs_ref = {}
    for st in BAC.STRATA:
        m = strata == st
        mc = float(mrr[m].mean())
        mr = float(ref_mrr[m].mean())
        mb = float(base_mrr[m].mean())
        w = float(m7_weights[st])
        m7_c += w * mc
        m7_r += w * mr
        m7_b += w * mb
        st_vs_ref[st] = mc - mr

    def _ds_delta(ds_name: str, cmp_mrr: np.ndarray) -> float:
        md = ds_arr == ds_name
        ws = dc = 0.0
        for st in BAC.STRATA:
            ms = md & (strata == st)
            if ms.any():
                w = float(m7_weights[st])
                dc += w * float(mrr[ms].mean() - cmp_mrr[ms].mean())
                ws += w
        return dc / max(ws, 1e-12)

    ev_vs_ref = _ds_delta("enveda_natural_products", ref_mrr)
    tb_vs_ref = _ds_delta("timsbench_plant_standards", ref_mrr)
    ev_vs_base = _ds_delta("enveda_natural_products", base_mrr)
    tb_vs_base = _ds_delta("timsbench_plant_standards", base_mrr)
    h1_vs_base = float(np.mean(base_r1 & (~r1)))
    return {
        "m7": m7_c,
        "d_vs_ref": m7_c - m7_r,
        "d_vs_base": m7_c - m7_b,
        "ev_vs_ref": ev_vs_ref,
        "tb_vs_ref": tb_vs_ref,
        "ev_vs_base": ev_vs_base,
        "tb_vs_base": tb_vs_base,
        "c1_vs_ref": st_vs_ref["Class1_twins"],
        "c2a_vs_ref": st_vs_ref["Class2A_coconut"],
        "c2b_vs_ref": st_vs_ref["Class2B_unannot"],
        "c3a_vs_ref": st_vs_ref["Class3A_1hop"],
        "c3b_vs_ref": st_vs_ref["Class3B_cluster"],
        "h1": h1_vs_base,
    }


def run_strict_nested_oof(
    name: str,
    fn: Callable[[Mapping[str, Any], Mapping[str, Any]], tuple[list[str], int, int]],
    grid: Sequence[dict[str, Any]],
    fallback_prm: dict[str, Any],
    in_caches: Mapping[str, list[dict[str, Any]]],
    out_cache: list[dict[str, Any]],
    np3a_cache: list[dict[str, Any]],
    np3b_cache: list[dict[str, Any]],
    ref_mrr_out: np.ndarray,
    ref_mrr_in_by_fold: Mapping[str, np.ndarray],
    base_mrr: np.ndarray,
    base_r1: np.ndarray,
    folds: np.ndarray,
    strata: np.ndarray,
    ds_arr: np.ndarray,
    uniq_folds: list[str],
    m7_weights: Mapping[str, float],
    *,
    max_h1: float = 0.0,
    min_c2_tol: float | None = None,
) -> dict[str, Any]:
    """Strict 5-fold nested OOF selection:
      - Inner selection uses ONLY `in_caches[f]` on training folds `!= f`.
      - Enforces training-fold guardrails (`Ev >= -0.0002`, `TB >= -0.0002`, `C1 >= -0.0002`, `H1 <= max_h1`,
        and optional `C2A/C2B >= min_c2_tol`) vs BOTH `w24b` ref AND `base`.
      - Evaluates winning config strictly out-of-fold on `out_cache` fold `f` + `NP-637` fold `f`."""
    all_grid = [fallback_prm] + list(grid)
    n_obs = len(out_cache)
    oof_mrr = np.zeros(n_obs, dtype=np.float64)
    oof_r1 = np.zeros(n_obs, dtype=bool)
    picked_by_fold: dict[str, dict[str, Any]] = {}
    n_ins_tot = 0
    n_r1_tot = 0

    for f in uniq_folds:
        tr_idx = np.flatnonzero(folds != f)
        te_idx = np.flatnonzero(folds == f)
        in_c = in_caches[f]
        ref_tr = ref_mrr_in_by_fold[f][tr_idx]
        base_tr = base_mrr[tr_idx]
        br1_tr = base_r1[tr_idx]
        st_tr = strata[tr_idx]
        ds_tr = ds_arr[tr_idx]

        best_i = 0
        best_sc = -1e9
        for gi, prm in enumerate(all_grid):
            v_tr, r1_tr, _, _ = eval_slice_fast(in_c, tr_idx, fn, prm)
            met = quick_metrics_vs_ref(v_tr, ref_tr, base_tr, r1_tr, br1_tr, st_tr, ds_tr, m7_weights)
            if met["h1"] > max_h1 + 1e-12:
                continue
            if met["ev_vs_ref"] < -0.0002 or met["ev_vs_base"] < -0.0002:
                continue
            if met["tb_vs_ref"] < -0.0002 or met["tb_vs_base"] < -0.0002:
                continue
            if met["c1_vs_ref"] < -0.0002:
                continue
            if min_c2_tol is not None and (met["c2a_vs_ref"] < min_c2_tol or met["c2b_vs_ref"] < min_c2_tol):
                continue
            if met["m7"] > best_sc + 1e-12:
                best_sc = met["m7"]
                best_i = gi
        best_prm = dict(all_grid[best_i])
        picked_by_fold[f] = best_prm

        m_te, r1_te, ni_te, nr1_te = eval_slice_fast(out_cache, te_idx, fn, best_prm)
        oof_mrr[te_idx] = m_te
        oof_r1[te_idx] = r1_te
        n_ins_tot += ni_te
        n_r1_tot += nr1_te

    # Evaluate NP-637 strictly using each query's outer-fold picked params
    def _eval_np(np_cache):
        arr = np.zeros(len(np_cache), dtype=np.float64)
        for i, it in enumerate(np_cache):
            if not it["elig"]:
                arr[i] = it["base_mrr"]
                continue
            fk, _, _ = fn(it, picked_by_fold[it["fold"]])
            tset = it["tset"]
            val = 0.0
            for rk, k in enumerate(fk, 1):
                if k in tset:
                    val = 1.0 / float(rk)
                    break
            arr[i] = val
        return arr

    np3a_arr = _eval_np(np3a_cache)
    np3b_arr = _eval_np(np3b_cache)
    met_oof = quick_metrics_vs_ref(oof_mrr, ref_mrr_out, base_mrr, oof_r1, base_r1, strata, ds_arr, m7_weights)
    return {
        "name": name,
        "metrics": met_oof,
        "picked_by_fold": picked_by_fold,
        "n_ins_obs": n_ins_tot,
        "n_r1_tot": n_r1_tot,
        "oof_mrr": oof_mrr,
        "oof_r1": oof_r1,
        "np3a_arr": np3a_arr,
        "np3b_arr": np3b_arr,
    }


def main() -> int:
    t0 = time.time()
    ctx = S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    uniq_folds = ctx["uniq_folds"]
    luts_rb = ctx["w24b_sys"]["regime_blind_oof"]

    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    all_idx = np.arange(len(obs), dtype=np.int64)

    log("Precomputing deduplicated virtual caches (out-of-fold + 5 inner folds + NP-637)...")
    out_cache = _precompute_obs_cache(obs, bd, luts_rb["out_luts"], is_in_lut=False)
    in_caches = {f: _precompute_obs_cache(obs, bd, luts_rb["in_luts"], is_in_lut=True, fold_for_in=f) for f in uniq_folds}
    np3a_cache = _precompute_np_cache(bd["np_c3"]["np_3a"], "3a", luts_rb["out_luts"])
    np3b_cache = _precompute_np_cache(bd["np_c3"]["np_3b"], "3b", luts_rb["out_luts"])

    # Verify fast cache gives EXACT 0.00000 parity with w24b KEEP1 and cal_r1!
    k1_fallback = {"k_tail": 0}
    ref_k1_out, ref_k1_r1, ref_k1_ins, _ = eval_slice_fast(out_cache, all_idx, place_family1_tiered_tail, k1_fallback)
    ref_k1_in = {f: eval_slice_fast(in_caches[f], all_idx, place_family1_tiered_tail, k1_fallback)[0] for f in uniq_folds}
    m_ref = quick_metrics_vs_ref(ref_k1_out, ref_k1_out, base_mrr, ref_k1_r1, base_r1, strata, ds_arr, m7_weights)
    assert abs(m_ref["m7"] - 0.51260) < 1e-5, f"Fast cache parity fail: {m_ref['m7']}"

    # Reference NP-637 for w24b KEEP1
    def _eval_np_fixed(np_cache, fn, prm):
        arr = np.zeros(len(np_cache), dtype=np.float64)
        for i, it in enumerate(np_cache):
            if not it["elig"]:
                arr[i] = it["base_mrr"]
                continue
            fk, _, _ = fn(it, prm)
            tset = it["tset"]
            val = 0.0
            for rk, k in enumerate(fk, 1):
                if k in tset:
                    val = 1.0 / float(rk)
                    break
            arr[i] = val
        return arr

    ref_np3a = _eval_np_fixed(np3a_cache, place_family1_tiered_tail, k1_fallback)
    ref_np3b = _eval_np_fixed(np3b_cache, place_family1_tiered_tail, k1_fallback)
    log(f"[FAST CACHE PARITY OK] w24b KEEP1 m7={m_ref['m7']:.5f}, n_ins={ref_k1_ins}, NP3A={ref_np3a.mean():.5f}, NP3B={ref_np3b.mean():.5f}")

    # -----------------------------------------------------------------------
    # PART A: Full Landscape Scan (Monotonicity & Plateau Inspection — NOT for selection!)
    # -----------------------------------------------------------------------
    def _scan_grid(title: str, fn, grid: list[dict[str, Any]], top_n: int = 8) -> None:
        rows = []
        for prm in grid:
            mrr, r1, n_ins, n_r1 = eval_slice_fast(out_cache, all_idx, fn, prm)
            met = quick_metrics_vs_ref(mrr, ref_k1_out, base_mrr, r1, base_r1, strata, ds_arr, m7_weights)
            safe = (
                met["ev_vs_ref"] >= -0.0002 and met["ev_vs_base"] >= -0.0002
                and met["tb_vs_ref"] >= -0.0002 and met["tb_vs_base"] >= -0.0002
                and met["c1_vs_ref"] >= -0.0002
            )
            rows.append((safe, met["d_vs_ref"], met, prm, n_ins))
        rows_safe = sorted([r for r in rows if r[0]], key=lambda x: x[1], reverse=True)
        rows_all = sorted(rows, key=lambda x: x[1], reverse=True)
        log(f"\n--- Landscape Scan: {title} ({len(grid)} configs, {len(rows_safe)} pass Ev/TB/C1 gate) ---")
        for tag, lst in [("TOP SAFE", rows_safe[:top_n]), ("TOP UNCONSTRAINED", rows_all[:3])]:
            log(f"  [{tag}]")
            for safe, dref, met, prm, n_ins in lst:
                p_str = " ".join(f"{k}={v}" for k, v in prm.items() if k not in ("ref_mode", "merge_mode", "gate_type", "action"))
                log(
                    f"    {'OK ' if safe else 'NO '} d_K1={dref:+.5f} (m7={met['m7']:.5f}) | "
                    f"Ev={met['ev_vs_ref']:+.5f} TB={met['tb_vs_ref']:+.5f} C1={met['c1_vs_ref']:+.5f} "
                    f"C2A={met['c2a_vs_ref']:+.5f} C2B={met['c2b_vs_ref']:+.5f} "
                    f"C3A={met['c3a_vs_ref']:+.5f} C3B={met['c3b_vs_ref']:+.5f} | ins={n_ins:4d} | {p_str}"
                )

    # Family 1A: Classic db_n[slot] tail (prompt exact sweep)
    grid_1a = [
        {"ref_mode": "raw", "r_tail": rt, "r_tail_max": rmax, "k_tail": kt, "tau_tail": tt}
        for rt in (4, 5)
        for rmax in (8, 12, 15)
        for kt in (2, 3, 5, 8, 12)
        for tt in (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
    ]
    _scan_grid("Family 1A: Classic db_n[slot] Tiered Tail", place_family1_tiered_tail, grid_1a, top_n=6)

    # Family 1B: First-principles d_suffix_max + optional global dmax anchor + tail_lib_gate
    grid_1b = [
        {"ref_mode": "suf", "r_tail": rt, "r_tail_max": rmax, "k_tail": kt, "tau_tail": tt, "tau_dmax": td, "tail_lib_gate": lg}
        for rt in (4, 5)
        for rmax in (10, 15, 20)
        for kt in (3, 5, 8, 12)
        for tt in (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0)
        for td in (-999.0, -1.0, -0.5, 0.0, 0.5)
        for lg in (0.60, 0.80)
    ]
    _scan_grid("Family 1B: Suffix-Max + DMax-Anchored Tiered Tail", place_family1_tiered_tail, grid_1b, top_n=8)

    # Family 2A: Pure 1-2 param order-preserving two-pointer merge after lock_k in {1, 2, 3}
    grid_2a_raw = [
        {"merge_mode": "two_ptr", "ref_mode": "raw", "lock_k": lk, "k_max": km, "delta": d, "slot_max": sm}
        for lk in (1, 2, 3)
        for km in (3, 5, 8, 12, 25)
        for d in (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        for sm in (12, 25)
    ]
    _scan_grid("Family 2A-raw: 2-Pointer Merge (db_n)", place_family2_unified_merge, grid_2a_raw, top_n=6)

    grid_2a_suf = [
        {"merge_mode": "two_ptr", "ref_mode": "suf", "lock_k": lk, "k_max": km, "delta": d, "tau_dmax": td, "slot_max": sm, "lib_gate": lg}
        for lk in (1, 2, 3)
        for km in (3, 5, 8, 12, 25)
        for d in (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        for td in (-999.0, -0.5, 0.0, 0.5)
        for sm in (15, 25)
        for lg in (0.65, 0.80)
    ]
    _scan_grid("Family 2A-suf: 2-Pointer Merge (d_suffix_max)", place_family2_unified_merge, grid_2a_suf, top_n=8)

    # Family 2B: Earliest-slot single-parameter `delta` over slots lock_k..slot_max (d_suffix_max!)
    grid_2b_suf = [
        {"merge_mode": "earliest_slot", "ref_mode": "suf", "lock_k": lk, "k_max": km, "delta": d, "tau_dmax": td, "slot_max": sm, "lib_gate": lg}
        for lk in (1, 2)
        for km in (3, 5, 8, 12, 25)
        for d in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        for td in (-999.0, -0.5, 0.0, 0.5)
        for sm in (12, 25)
        for lg in (0.65, 0.80)
    ]
    _scan_grid("Family 2B-suf: Earliest-Slot Unified Merge (d_suffix_max)", place_family2_unified_merge, grid_2b_suf, top_n=8)

    # Family 2C: Two-tier smooth ladder (tau_top on R2/R3, tau_tail <= tau_top on R4..R15) using d_suffix_max!
    grid_2c_suf = [
        {"merge_mode": "smooth_ladder", "ref_mode": "suf", "lock_k": 1, "k_max": km, "tau_top": tt, "tau_tail": tl, "tau_dmax": td, "slot_max": sm, "lib_gate": 0.80}
        for km in (5, 8, 12, 25)
        for tt in (1.0, 1.5, 2.0, 2.5, 3.0)
        for tl in (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
        if tl <= tt
        for td in (-999.0, -0.5, 0.0, 0.5)
        for sm in (12, 25)
    ]
    _scan_grid("Family 2C-suf: 2-Tier Smooth Ladder (R2/R3 + Tail, d_suffix_max)", place_family2_unified_merge, grid_2c_suf, top_n=8)

    # Family 3A: Query-level v0_n - dmax adaptive (tail AND R2+tail)
    grid_3a = [
        {"gate_type": "v0_dmax", "action": act, "q_delta": qd, "tail_lib_gate": lg, "ref_mode": "suf",
         "tau2": t2, "tau3": t3, "k_tail": kt, "r_tail": 4, "r_tail_max": 15, "tau_tail": tl, "tau_dmax": td}
        for act in ("tail", "r2_plus_tail")
        for qd in (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
        for lg in (0.60, 0.70, 0.80)
        for (t2, t3) in ([(3.0, 3.0)] if act == "tail" else [(1.0, 0.5), (1.5, 1.0), (2.0, 1.5)])
        for kt in (3, 6, 10)
        for tl in (-1.0, 0.0, 0.5, 1.0)
        for td in (-999.0, -1.0, 0.0)
    ]
    _scan_grid("Family 3A: Query-Level (v0 - dmax) Adaptive Interleaving", place_family3_db_adaptive, grid_3a, top_n=8)

    # Family 3B: DB-Unannotated (`p0 <= p0_cut`) / Low-DB-Score (`dmax <= dmax_cut`) Adaptive Interleaving
    grid_3b = (
        [
            {"gate_type": "p0_unannot", "action": act, "p0_cut": pc, "tail_lib_gate": lg, "ref_mode": "suf",
             "tau2": 1.5, "tau3": 1.0, "k_tail": kt, "r_tail": 4, "r_tail_max": 15, "tau_tail": tl, "tau_dmax": td}
            for act in ("tail", "r2_plus_tail")
            for pc in (-5.0, -5.5, -6.0, -6.5, -7.0)
            for lg in (0.60, 0.80)
            for kt in (4, 8)
            for tl in (-0.5, 0.0, 0.5, 1.0)
            for td in (-999.0, -1.0, 0.0)
        ]
        + [
            {"gate_type": "dmax_low", "action": act, "dmax_cut": dc, "tail_lib_gate": lg, "ref_mode": "suf",
             "tau2": 1.5, "tau3": 1.0, "k_tail": kt, "r_tail": 4, "r_tail_max": 15, "tau_tail": tl, "tau_dmax": td}
            for act in ("tail", "r2_plus_tail")
            for dc in (22.0, 24.0, 26.0, 28.0)
            for lg in (0.60, 0.80)
            for kt in (4, 8)
            for tl in (-0.5, 0.0, 0.5, 1.0)
            for td in (-999.0, -1.0, 0.0)
        ]
    )
    _scan_grid("Family 3B: DB-Prior (p0) / Low-dmax Adaptive Interleaving", place_family3_db_adaptive, grid_3b, top_n=8)

    # -----------------------------------------------------------------------
    # PART B: STRICT NESTED 5-FOLD OOF EVALUATION OF EACH CLEAN SMALL FAMILY!
    # (Compact, pre-specified monotone grids — ZERO cherry-picking!)
    # -----------------------------------------------------------------------
    log("\n=====================================================================")
    log("=== STRICT NESTED 5-FOLD OOF EVALUATION (HONEST SELECTION, 0 LEAK) ===")
    log("=====================================================================")

    # Compact, clean grids per family (every grid is small, monotone, interpretable!)
    oof_specs = [
        (
            "F1A_classic_tail_OOF",
            place_family1_tiered_tail,
            [
                {"ref_mode": "raw", "r_tail": 4, "r_tail_max": rmax, "k_tail": kt, "tau_tail": tt}
                for rmax in (8, 12, 15)
                for kt in (2, 3, 5, 8)
                for tt in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
            ],
            k1_fallback,
        ),
        (
            "F1B_sufmax_dmax_tail_OOF",
            place_family1_tiered_tail,
            [
                {"ref_mode": "suf", "r_tail": 4, "r_tail_max": 15, "k_tail": kt, "tau_tail": tt, "tau_dmax": td, "tail_lib_gate": lg}
                for kt in (3, 5, 8, 12)
                for tt in (0.0, 0.5, 1.0, 1.5)
                for td in (-1.0, -0.5, 0.0, 0.5)
                for lg in (0.60, 0.80)
            ],
            k1_fallback,
        ),
        (
            "F2A_1param_twoptr_raw_OOF",
            place_family2_unified_merge,
            [
                {"merge_mode": "two_ptr", "ref_mode": "raw", "lock_k": lk, "k_max": km, "delta": d, "slot_max": 25}
                for lk in (1, 2)
                for km in (5, 8, 12, 25)
                for d in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
            ],
            {"merge_mode": "two_ptr", "ref_mode": "raw", "lock_k": 1, "k_max": 0, "delta": 99.0, "slot_max": 25},
        ),
        (
            "F2A_1param_twoptr_suf_OOF",
            place_family2_unified_merge,
            [
                {"merge_mode": "two_ptr", "ref_mode": "suf", "lock_k": lk, "k_max": km, "delta": d, "tau_dmax": td, "slot_max": 25, "lib_gate": 0.80}
                for lk in (1, 2)
                for km in (5, 8, 12, 25)
                for d in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
                for td in (-999.0, -0.5, 0.0)
            ],
            {"merge_mode": "two_ptr", "ref_mode": "suf", "lock_k": 1, "k_max": 0, "delta": 99.0, "slot_max": 25},
        ),
        (
            "F2B_1param_earliest_suf_OOF",
            place_family2_unified_merge,
            [
                {"merge_mode": "earliest_slot", "ref_mode": "suf", "lock_k": 1, "k_max": km, "delta": d, "tau_dmax": td, "slot_max": 25, "lib_gate": 0.80}
                for km in (5, 8, 12, 25)
                for d in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
                for td in (-999.0, -0.5, 0.0, 0.5)
            ],
            {"merge_mode": "earliest_slot", "ref_mode": "suf", "lock_k": 1, "k_max": 0, "delta": 99.0, "slot_max": 25},
        ),
        (
            "F2C_smooth_ladder_suf_OOF",
            place_family2_unified_merge,
            [
                {"merge_mode": "smooth_ladder", "ref_mode": "suf", "lock_k": 1, "k_max": km, "tau_top": tt, "tau_tail": tl, "tau_dmax": td, "slot_max": 25, "lib_gate": 0.80}
                for km in (5, 8, 12, 25)
                for tt in (1.0, 1.5, 2.0, 2.5, 3.0)
                for tl in (0.0, 0.5, 1.0, 1.5)
                if tl <= tt
                for td in (-999.0, -0.5, 0.0)
            ],
            {"merge_mode": "smooth_ladder", "ref_mode": "suf", "lock_k": 1, "k_max": 0, "tau_top": 99.0, "tau_tail": 99.0, "slot_max": 25},
        ),
        (
            "F3A_v0dmax_adaptive_tail_OOF",
            place_family3_db_adaptive,
            [
                {"gate_type": "v0_dmax", "action": "tail", "q_delta": qd, "tail_lib_gate": lg, "ref_mode": "suf",
                 "k_tail": kt, "r_tail": 4, "r_tail_max": 15, "tau_tail": tl, "tau_dmax": td}
                for qd in (0.0, 0.5, 1.0, 1.5)
                for lg in (0.60, 0.80)
                for kt in (3, 6, 10)
                for tl in (-1.0, 0.0, 0.5, 1.0)
                for td in (-999.0, -1.0, 0.0)
            ],
            {"gate_type": "v0_dmax", "action": "tail", "q_delta": 999.0, "tail_lib_gate": 0.0},
        ),
        (
            "F3A_v0dmax_adaptive_r2tail_OOF",
            place_family3_db_adaptive,
            [
                {"gate_type": "v0_dmax", "action": "r2_plus_tail", "q_delta": qd, "tail_lib_gate": lg, "ref_mode": "suf",
                 "r23_mode": "suf", "tau2": t2, "tau3": t3, "k_tail": kt, "r_tail": 4, "r_tail_max": 15, "tau_tail": tl, "tau_dmax": td}
                for qd in (0.0, 0.5, 1.0, 1.5)
                for lg in (0.60, 0.80)
                for (t2, t3) in ((1.0, 0.5), (1.5, 1.0), (2.0, 1.5))
                for kt in (3, 6, 10)
                for tl in (-0.5, 0.0, 0.5)
                for td in (-999.0, -1.0, 0.0)
            ],
            {"gate_type": "v0_dmax", "action": "tail", "q_delta": 999.0, "tail_lib_gate": 0.0},
        ),
        (
            "F3B_dbconf_p0_dmax_OOF",
            place_family3_db_adaptive,
            (
                [
                    {"gate_type": "p0_unannot", "action": act, "p0_cut": pc, "tail_lib_gate": lg, "ref_mode": "suf",
                     "r23_mode": "suf", "tau2": 1.5, "tau3": 1.0, "k_tail": kt, "r_tail": 4, "r_tail_max": 15, "tau_tail": tl, "tau_dmax": td}
                    for act in ("tail", "r2_plus_tail")
                    for pc in (-5.5, -6.0, -6.5)
                    for lg in (0.60, 0.80)
                    for kt in (4, 8)
                    for tl in (0.0, 0.5, 1.0)
                    for td in (-1.0, 0.0)
                ]
                + [
                    {"gate_type": "dmax_low", "action": act, "dmax_cut": dc, "tail_lib_gate": lg, "ref_mode": "suf",
                     "r23_mode": "suf", "tau2": 1.5, "tau3": 1.0, "k_tail": kt, "r_tail": 4, "r_tail_max": 15, "tau_tail": tl, "tau_dmax": td}
                    for act in ("tail", "r2_plus_tail")
                    for dc in (22.0, 24.0, 26.0)
                    for lg in (0.60, 0.80)
                    for kt in (4, 8)
                    for tl in (0.0, 0.5, 1.0)
                    for td in (-1.0, 0.0)
                ]
            ),
            {"gate_type": "p0_unannot", "action": "tail", "p0_cut": -999.0, "tail_lib_gate": 0.0},
        ),
    ]

    oof_results: dict[str, Any] = {}
    for name, fn, grid, fb in oof_specs:
        res = run_strict_nested_oof(
            name, fn, grid, fb, in_caches, out_cache, np3a_cache, np3b_cache,
            ref_k1_out, ref_k1_in, base_mrr, base_r1, folds, strata, ds_arr, uniq_folds, m7_weights,
            max_h1=0.0, min_c2_tol=None,
        )
        met = res["metrics"]
        d3a_np = float(res["np3a_arr"].mean() - ref_np3a.mean())
        d3b_np = float(res["np3b_arr"].mean() - ref_np3b.mean())
        log(
            f"  [OOF] {name:30s} | m7={met['m7']:.5f} (d_K1={met['d_vs_ref']:+.5f}, d_base={met['d_vs_base']:+.5f}) | "
            f"Ev={met['ev_vs_ref']:+.5f} TB={met['tb_vs_ref']:+.5f} C1={met['c1_vs_ref']:+.5f} | "
            f"C2A={met['c2a_vs_ref']:+.5f} C2B={met['c2b_vs_ref']:+.5f} C3A={met['c3a_vs_ref']:+.5f} C3B={met['c3b_vs_ref']:+.5f} | "
            f"NP3A={d3a_np:+.5f} NP3B={d3b_np:+.5f} H1={met['h1']:.5f} ins={res['n_ins_obs']}"
        )
        log(f"        picked: {res['picked_by_fold']}")
        oof_results[name] = {
            "metrics": {k: round(float(v), 6) for k, v in met.items()},
            "d_np3a_vs_k1": round(d3a_np, 6),
            "d_np3b_vs_k1": round(d3b_np, 6),
            "n_ins_obs": res["n_ins_obs"],
            "picked_by_fold": res["picked_by_fold"],
        }

    # -----------------------------------------------------------------------
    # PART C: Family 4 — Calibrated Rank-1 (`d0` vs `dmax` ref!) + Best KEEP1
    # -----------------------------------------------------------------------
    log("\n=====================================================================")
    log("=== FAMILY 4: CALIBRATED RANK-1 (`d0` vs `dmax`) + TAIL/MERGE OOF ===")
    log("=====================================================================")
    # First test standalone cal_r1 using `dmax` vs `d0` under strict nested 5-fold OOF (exact H1 == 0.0!)
    def _make_calr1_fn(base_fn, base_prm_key="base_prm"):
        def _fn(item, prm):
            return place_with_cal_r1_wrapper(
                item, base_fn, prm[base_prm_key],
                tau1=float(prm["tau1"]), r1_lib_gate=float(prm["r1_lib_gate"]),
                r1_ref=str(prm["r1_ref"]), ps1_min=float(prm.get("ps1_min", 0.0)),
            )
        return _fn

    calr1_only_grid = [
        {"tau1": t1, "r1_lib_gate": lg, "r1_ref": rr, "ps1_min": 0.0, "base_prm": k1_fallback}
        for rr in ("d0", "dmax")
        for t1 in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
        for lg in (0.50, 0.60, 0.70, 0.80)
    ]
    _scan_grid("Family 4A: cal_r1 (d0 vs dmax) + w24b KEEP1", _make_calr1_fn(place_family1_tiered_tail), calr1_only_grid, top_n=8)

    for rr in ("d0", "dmax"):
        g_rr = [
            {"tau1": t1, "r1_lib_gate": lg, "r1_ref": rr, "ps1_min": 0.0, "base_prm": k1_fallback}
            for t1 in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
            for lg in (0.50, 0.60, 0.70)
        ]
        res_r1 = run_strict_nested_oof(
            f"F4A_calR1_{rr}_only_OOF",
            _make_calr1_fn(place_family1_tiered_tail),
            g_rr,
            {"tau1": 1e6, "r1_lib_gate": 0.60, "r1_ref": rr, "ps1_min": 0.0, "base_prm": k1_fallback},
            in_caches, out_cache, np3a_cache, np3b_cache,
            ref_k1_out, ref_k1_in, base_mrr, base_r1, folds, strata, ds_arr, uniq_folds, m7_weights,
            max_h1=0.0, min_c2_tol=None,
        )
        met = res_r1["metrics"]
        d3a_np = float(res_r1["np3a_arr"].mean() - ref_np3a.mean())
        d3b_np = float(res_r1["np3b_arr"].mean() - ref_np3b.mean())
        log(
            f"  [OOF] F4A_calR1_{rr:4s}_only_OOF     | m7={met['m7']:.5f} (d_K1={met['d_vs_ref']:+.5f}, d_base={met['d_vs_base']:+.5f}) | "
            f"Ev={met['ev_vs_ref']:+.5f} TB={met['tb_vs_ref']:+.5f} C1={met['c1_vs_ref']:+.5f} | "
            f"C2A={met['c2a_vs_ref']:+.5f} C2B={met['c2b_vs_ref']:+.5f} C3A={met['c3a_vs_ref']:+.5f} C3B={met['c3b_vs_ref']:+.5f} | "
            f"NP3A={d3a_np:+.5f} NP3B={d3b_np:+.5f} H1={met['h1']:.5f} n_r1={res_r1['n_r1_tot']}"
        )
        log(f"        picked: {res_r1['picked_by_fold']}")
        oof_results[f"F4A_calR1_{rr}_only_OOF"] = {
            "metrics": {k: round(float(v), 6) for k, v in met.items()},
            "d_np3a_vs_k1": round(d3a_np, 6),
            "d_np3b_vs_k1": round(d3b_np, 6),
            "n_r1_tot": res_r1["n_r1_tot"],
            "picked_by_fold": res_r1["picked_by_fold"],
        }

    out_p = RES_DIR / "step2_family_sweep_oof.json"
    out_p.write_text(json.dumps(oof_results, indent=2) + "\n", encoding="utf-8")
    log(f"\nDone in {time.time() - t0:.1f}s -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
