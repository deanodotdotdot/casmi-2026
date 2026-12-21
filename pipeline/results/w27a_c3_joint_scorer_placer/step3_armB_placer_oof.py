#!/usr/bin/env python3
"""Wave 27A Step 3 (Arm B): Strict Double-Nested 5-Fold OOF Exploration of Upgraded
Virtual-vs-DB Placement (`sufmax_v2`) on Fixed W24B `regime_blind_oof` Virtual Ranking.

Fast precomputed-channel implementation (~60-90s total on CPU, 0.0 CU, 0 CASMI, 0 sealed_1_3).
Compares cleanly:
  - Tier-0 (ZERO lines outside `mass_vnp.py`! Uses ONLY signals ALREADY passed to `mass_vnp.py`):
      * B1a: Matched Tier-0 neural re-weighting (`cv2 + w_g2*g2 + w_fi*fiora`) inside `suf_max`
      * B2a: Clean monotone Class-3 evidence bonuses (`gap_p2`, `score_p2`, `ps_max`, `n_par`, `db_g2`, `-lib_max`)
      * B2b-T0: Strict double-nested non-negative logistic placement gate (Tier-0 signals only, calibrated cliff buffer!)
      * B3: Non-blocking two-pointer merge + multi-virtual Rank-1 + soft `r1_lib_gate`
  - Tier-1 (0 lines in `stage.py`/`fusion.py`, 2-line cache save of DB `ana`/`w13` in `prod_scorer.py`/`scorer.py`):
      * B1b: Exact matched `F7-AnaCross` (`cv2 + w_ana * anacross`) inside `suf_max`
      * B1c: Exact matched `F7-AnaCross + W13-C1` inside `suf_max`
      * B2b-T1: Strict double-nested non-negative logistic placement gate WITH matched `F7-AnaCross`!

EVERY weight AND threshold is fit/selected STRICTLY inside inner folds `folds != f_out`
using inner-OOF `in_caches[f_out]` (ZERO 1st- or 2nd-order outer-fold leakage!).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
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
from scipy.optimize import minimize  # noqa: E402

from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as W26C_S1  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2_family_sweep_oof as W26C_S2  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step1_parity_and_xray as W27A_S1  # noqa: E402

RES_DIR = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Fast Rich Item Cache Builder (with Precomputed Matched Channels)
# ---------------------------------------------------------------------------

def _sufmax_guarded(arr: Sequence[float]) -> tuple[list[float], float]:
    n = len(arr)
    if n == 0:
        return [], float("nan")
    suf = [float("-inf")] * n
    cur = float("-inf")
    for i in range(n - 1, -1, -1):
        v = float(arr[i])
        if math.isfinite(v) and v > cur:
            cur = v
        suf[i] = cur
    dmax = cur if math.isfinite(cur) else float("nan")
    guarded = [suf[i] if (math.isfinite(float(arr[i])) and math.isfinite(suf[i])) else float("nan") for i in range(n)]
    return guarded, dmax


def build_virtual_rich_lookup(top25_u2: pd.DataFrame, w24b_neural: pd.DataFrame) -> dict[tuple[str, str, str, str], dict[str, float]]:
    neu_cols = [
        "dataset", "molecule_id", "smiles",
        "rk_zmean", "rk_mean", "g2_hybrid", "g2_ent", "fiora_hybrid", "fiora_entropy",
        "flare_v1", "flare_v2", "w13_h2", "w13_h1", "anacross_3a", "anacross_3b", "s_neural_virt",
    ]
    vdf = top25_u2.merge(w24b_neural[neu_cols], on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    vdf["anacross_cond"] = np.where(vdf["condition"] == "3b", vdf["anacross_3b"], vdf["anacross_3a"])
    out: dict[tuple[str, str, str, str], dict[str, float]] = {}
    for r in vdf.itertuples(index=False):
        k = (str(r.condition), str(r.dataset), str(r.molecule_id), str(r.comp_key))
        lo = float(r.best_logodds)
        out[k] = {
            "vn": float(r.s_neural_virt),
            "rk": float(r.rk_zmean),
            "g2": float(r.g2_hybrid),
            "g2_ent": float(r.g2_ent),
            "fi": float(r.fiora_hybrid),
            "f2": float(r.flare_v2),
            "h2": float(r.w13_h2),
            "ana": float(r.anacross_cond),
            "ps": max(float(r.ps_modcos), float(r.batch_ps_modcos)),
            "l1np": math.log1p(max(0.0, float(r.n_par_t0) + float(r.n_par_t1))),
            "lo": lo if lo > -9.0 else 0.0,
        }
    return out


# Precompute matched neural channel keys on every item once -> 15x faster grid sweeps!
MATCHED_SPECS: dict[str, tuple[float, float, float, float]] = {
    "cv2": (0.0, 0.0, 0.0, 0.0),          # (w_ana, w_h2, w_g2, w_fi)
    "t0_fi05": (0.0, 0.0, 0.0, 0.5),
    "t0_fi10": (0.0, 0.0, 0.0, 1.0),
    "t0_gf05": (0.0, 0.0, 0.5, 0.5),
    "t0_gf10": (0.0, 0.0, 1.0, 1.0),
    "ana025": (0.25, 0.0, 0.0, 0.0),
    "ana050": (0.50, 0.0, 0.0, 0.0),
    "ana075": (0.75, 0.0, 0.0, 0.0),
    "ana100": (1.00, 0.0, 0.0, 0.0),
    "ana125": (1.25, 0.0, 0.0, 0.0),
    "ana050_h2_05": (0.50, 0.5, 0.0, 0.0),
    "ana075_h2_05": (0.75, 0.5, 0.0, 0.0),
    "ana050_gf05": (0.50, 0.0, 0.5, 0.5),
}


def _attach_precomputed_channels(item: dict[str, Any]) -> None:
    db_n = item["db_n"]
    db_ana = item["db_ana"]
    db_h2 = item["db_h2"]
    db_g2 = item["db_g2"]
    db_fi = item["db_fi"]
    elig = item["elig"]
    suf_map: dict[str, tuple[list[float], float]] = {}
    vm_map: dict[str, list[float]] = {}

    for mkey, (wa, wh, wg, wf) in MATCHED_SPECS.items():
        if wa == 0.0 and wh == 0.0 and wg == 0.0 and wf == 0.0:
            suf_map[mkey] = (item["suf_n"], item["dmax_n"])
            vm_map[mkey] = [vc["vn"] for vc in elig]
        else:
            db_m = []
            for m in range(len(db_n)):
                v = db_n[m]
                if not math.isfinite(v):
                    db_m.append(float("nan"))
                    continue
                if wa != 0.0 and math.isfinite(db_ana[m]):
                    v += wa * db_ana[m]
                if wh != 0.0 and math.isfinite(db_h2[m]):
                    v += wh * (db_h2[m] / 0.04)
                if wg != 0.0 and math.isfinite(db_g2[m]):
                    v += wg * (db_g2[m] / 0.10)
                if wf != 0.0 and math.isfinite(db_fi[m]):
                    v += wf * (db_fi[m] / 0.10)
                db_m.append(v)
            suf_map[mkey] = _sufmax_guarded(db_m)
            vms = []
            for vc in elig:
                v = vc["vn"]
                if not math.isfinite(v):
                    vms.append(float("nan"))
                    continue
                if wa != 0.0 and math.isfinite(vc["ana"]):
                    v += wa * vc["ana"]
                if wh != 0.0 and math.isfinite(vc["h2"]):
                    v += wh * (vc["h2"] / 0.04)
                if wg != 0.0 and math.isfinite(vc["g2"]):
                    v += wg * (vc["g2"] / 0.10)
                if wf != 0.0 and math.isfinite(vc["fi"]):
                    v += wf * (vc["fi"] / 0.10)
                vms.append(v)
            vm_map[mkey] = vms
    item["suf_map"] = suf_map
    item["vm_map"] = vm_map


def build_rich_obs_cache(
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    lut_by_fold: Mapping[str, Mapping],
    db_ch: Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]],
    v_rich: Mapping[tuple[str, str, str, str], Mapping[str, float]],
    *,
    is_in_lut: bool = False,
    fold_for_in: str | None = None,
) -> list[dict[str, Any]]:
    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    cache: list[dict[str, Any]] = []
    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        st = str(om["stratum"])
        ds = str(om["dataset"])
        mid = str(om["molecule_id"])
        dm = (ds, mid)
        f = str(fold_for_in) if is_in_lut else str(om["fold"])
        lm = float(ar["lib_max"])
        db_keys = list(ar["top25_keys"][:25])
        tset = frozenset(om["truth_keys"])
        db_n = list(db_vec_obs[i])
        suf_n, dmax_n = _sufmax_guarded(db_n)

        def _vec(cn: str) -> list[float]:
            mp = db_ch[cn].get(dm, {})
            return [float(mp.get(k, float("nan"))) for k in db_keys]

        db_ana = _vec("ana")
        db_h2 = _vec("w13_h2")
        db_g2 = _vec("g2")
        db_fi = _vec("fiora")
        d0_g2 = db_g2[0] if db_g2 else float("nan")
        db_truth_rk = next((r for r, k in enumerate(db_keys, 1) if k in tset), 0)

        vcond = PU.STRATUM_TO_VIRT_COND[st]
        vcands = lut_by_fold[f].get((vcond, ds, mid), ())
        excl = set(db_keys) | frozenset(ar["shortlist_keys"])
        elig: list[dict[str, Any]] = []
        seen: set[str] = set()
        if vcands and lm < 0.80:
            for vc in vcands:
                ck = str(vc["comp_key"])
                if ck in excl or ck in seen:
                    continue
                seen.add(ck)
                vr = v_rich.get((vcond, ds, mid, ck))
                if vr is None:
                    continue
                elig.append({
                    "ck": ck,
                    "vn": float(vc["s_neural_virt"]),
                    "sc": float(vc["score_p2_oof"]),
                    "ps": vr["ps"],
                    "l1np": vr["l1np"],
                    "lo": vr["lo"],
                    "ana": vr["ana"],
                    "h2": vr["h2"],
                    "g2": vr["g2"],
                    "fi": vr["fi"],
                })
        for j, vc in enumerate(elig):
            vc["gap_sc"] = (vc["sc"] - elig[j + 1]["sc"]) if (j + 1 < len(elig)) else 0.0

        item = {
            "idx": i,
            "fold": str(om["fold"]),
            "stratum": st,
            "dataset": ds,
            "lm": lm,
            "base_mrr": float(bd["base_mrr"][i]),
            "base_r1": bool(bd["base_r1"][i]),
            "db_truth_rk": db_truth_rk,
            "db_keys": db_keys,
            "tset": tset,
            "db_n": db_n,
            "suf_n": suf_n,
            "dmax_n": dmax_n,
            "db_ana": db_ana,
            "db_h2": db_h2,
            "db_g2": db_g2,
            "db_fi": db_fi,
            "d0_g2": d0_g2,
            "dg2_weak": max(0.0, 0.55 - d0_g2) if math.isfinite(d0_g2) else 0.0,
            "elig": elig,
        }
        if elig:
            _attach_precomputed_channels(item)
        cache.append(item)
    return cache


def build_rich_np_cache(
    recs: Sequence[Mapping[str, Any]],
    vcond: str,
    out_luts: Mapping[str, Mapping],
    db_ch: Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]],
    v_rich: Mapping[tuple[str, str, str, str], Mapping[str, float]],
) -> list[dict[str, Any]]:
    cache: list[dict[str, Any]] = []
    for rec in recs:
        f = str(rec["fold"])
        ds = str(rec["dataset"])
        mid = str(rec["molecule_id"])
        dm = (ds, mid)
        lm = float(rec["lib_max"])
        db_keys = list(rec["top25_keys"][:25])
        db_n = list(rec["db_top25_n"])
        suf_n, dmax_n = _sufmax_guarded(db_n)
        tset = rec["truth_set"]

        def _vec(cn: str) -> list[float]:
            mp = db_ch[cn].get(dm, {})
            return [float(mp.get(k, float("nan"))) for k in db_keys]

        db_ana = _vec("ana")
        db_h2 = _vec("w13_h2")
        db_g2 = _vec("g2")
        db_fi = _vec("fiora")
        d0_g2 = db_g2[0] if db_g2 else float("nan")

        vcands = out_luts[f].get((vcond, ds, mid), ())
        excl = set(db_keys) | rec["shortlist_set"]
        elig: list[dict[str, Any]] = []
        seen: set[str] = set()
        if vcands and lm < 0.80:
            for vc in vcands:
                ck = str(vc["comp_key"])
                if ck in excl or ck in seen:
                    continue
                seen.add(ck)
                vr = v_rich.get((vcond, ds, mid, ck))
                if vr is None:
                    continue
                elig.append({
                    "ck": ck,
                    "vn": float(vc["s_neural_virt"]),
                    "sc": float(vc["score_p2_oof"]),
                    "ps": vr["ps"],
                    "l1np": vr["l1np"],
                    "lo": vr["lo"],
                    "ana": vr["ana"],
                    "h2": vr["h2"],
                    "g2": vr["g2"],
                    "fi": vr["fi"],
                })
        for j, vc in enumerate(elig):
            vc["gap_sc"] = (vc["sc"] - elig[j + 1]["sc"]) if (j + 1 < len(elig)) else 0.0

        item = {
            "fold": f,
            "cohort": str(rec["cohort"]),
            "lm": lm,
            "base_mrr": float(rec["base_mrr"]),
            "db_keys": db_keys,
            "tset": tset,
            "db_n": db_n,
            "suf_n": suf_n,
            "dmax_n": dmax_n,
            "db_ana": db_ana,
            "db_h2": db_h2,
            "db_g2": db_g2,
            "db_fi": db_fi,
            "d0_g2": d0_g2,
            "dg2_weak": max(0.0, 0.55 - d0_g2) if math.isfinite(d0_g2) else 0.0,
            "elig": elig,
        }
        if elig:
            _attach_precomputed_channels(item)
        cache.append(item)
    return cache


# ---------------------------------------------------------------------------
# Fast Generalized Monotone Suffix-Max Placer (`sufmax_v2`)
# ---------------------------------------------------------------------------

def place_sufmax_v2(item: Mapping[str, Any], prm: Mapping[str, Any]) -> tuple[list[str], int, int]:
    db_keys: list[str] = item["db_keys"]
    elig: list[dict[str, Any]] = item["elig"]
    lm = float(item["lm"])
    if not elig or not db_keys or lm >= float(prm.get("lib_gate", 0.80)):
        return db_keys, 0, 0

    mkey = str(prm.get("mkey", "cv2"))
    suf, dmax = item["suf_map"][mkey]
    vms = item["vm_map"][mkey]

    a_gap = float(prm.get("a_gap", 0.0))
    a_p2 = float(prm.get("a_p2", 0.0))
    a_ps = float(prm.get("a_ps", 0.0))
    a_np = float(prm.get("a_np", 0.0))
    a_dg2 = float(prm.get("a_dg2", 0.0))
    a_lib = float(prm.get("a_lib", 0.0))
    apply_bonus_tail = bool(prm.get("apply_bonus_tail", False))
    a_p2_t = float(prm.get("a_p2_t", a_p2 if apply_bonus_tail else 0.0))
    a_ps_t = float(prm.get("a_ps_t", a_ps if apply_bonus_tail else 0.0))
    a_dg2_t = float(prm.get("a_dg2_t", a_dg2 if apply_bonus_tail else 0.0))
    a_lib_t = float(prm.get("a_lib_t", a_lib if apply_bonus_tail else 0.0))
    dg2_weak = float(item["dg2_weak"])

    has_r1_b = (a_gap > 0.0 or a_p2 > 0.0 or a_ps > 0.0 or a_np > 0.0 or a_dg2 > 0.0 or a_lib > 0.0)
    has_t_b = (a_p2_t > 0.0 or a_ps_t > 0.0 or a_dg2_t > 0.0 or a_lib_t > 0.0)

    def _r1_b(vc: Mapping[str, Any]) -> float:
        if not has_r1_b:
            return 0.0
        b = 0.0
        if a_gap > 0.0:
            g = vc["gap_sc"]
            if g > 0.0:
                b += a_gap * (g if g < 8.0 else 8.0)
        if a_p2 > 0.0:
            p = vc["sc"] - 5.0
            if p > 0.0:
                b += a_p2 * (p if p < 8.0 else 8.0)
        if a_ps > 0.0:
            b += a_ps * vc["ps"]
        if a_np > 0.0:
            b += a_np * vc["l1np"]
        if a_dg2 > 0.0:
            b += a_dg2 * dg2_weak
        if a_lib > 0.0:
            b -= a_lib * lm
        return b

    def _t_b(vc: Mapping[str, Any]) -> float:
        if not has_t_b:
            return 0.0
        b = 0.0
        if a_p2_t > 0.0:
            p = vc["sc"] - 5.0
            if p > 0.0:
                b += a_p2_t * (p if p < 8.0 else 8.0)
        if a_ps_t > 0.0:
            b += a_ps_t * vc["ps"]
        if a_dg2_t > 0.0:
            b += a_dg2_t * dg2_weak
        if a_lib_t > 0.0:
            b -= a_lib_t * lm
        return b

    n_v = min(len(elig), int(prm.get("k_max", 25)))
    n_db = len(db_keys)
    allow_r1 = bool(prm.get("allow_r1", True))
    r1_lg = float(prm.get("r1_lib_gate", 0.60))
    tau1 = float(prm.get("tau1", 2.0))
    r1_max = int(prm.get("r1_max", 1))
    tau1_2nd = float(prm.get("tau1_2nd", tau1 + 1.0))
    delta_r2 = float(prm.get("delta_r2", 2.0))
    delta_r3 = float(prm.get("delta_r3", prm.get("delta_tail", 0.5)))
    delta_tail = float(prm.get("delta_tail", 0.5))
    non_blocking = bool(prm.get("non_blocking", False))

    out: list[str] = []
    used = [False] * n_v
    n_ins = 0
    n_r1 = 0

    if allow_r1 and lm < r1_lg and math.isfinite(dmax):
        v0_m = vms[0]
        if math.isfinite(v0_m) and ((v0_m - dmax) + _r1_b(elig[0])) >= tau1:
            out.append(elig[0]["ck"])
            used[0] = True
            n_ins = 1
            n_r1 = 1
            if r1_max >= 2 and n_v >= 2:
                v1_m = vms[1]
                if math.isfinite(v1_m) and ((v1_m - dmax) + _r1_b(elig[1])) >= tau1_2nd:
                    out.append(elig[1]["ck"])
                    used[1] = True
                    n_ins = 2

    out.append(db_keys[0])
    di = 1
    vi = 0
    while vi < n_v and used[vi]:
        vi += 1

    if not non_blocking:
        while len(out) < 25 and di < n_db:
            if vi < n_v:
                vm = vms[vi]
                sn = suf[di]
                if math.isfinite(vm) and math.isfinite(sn):
                    req = delta_r2 if di == 1 else (delta_r3 if di == 2 else delta_tail)
                    if ((vm - sn) + _t_b(elig[vi])) >= req:
                        out.append(elig[vi]["ck"])
                        used[vi] = True
                        vi += 1
                        while vi < n_v and used[vi]:
                            vi += 1
                        n_ins += 1
                        continue
            out.append(db_keys[di])
            di += 1
    else:
        t_bs = [_t_b(elig[j]) for j in range(n_v)] if has_t_b else None
        while len(out) < 25 and di < n_db:
            sn = suf[di]
            placed = False
            if math.isfinite(sn):
                req = delta_r2 if di == 1 else (delta_r3 if di == 2 else delta_tail)
                for j in range(n_v):
                    if used[j]:
                        continue
                    vm = vms[j]
                    if math.isfinite(vm) and ((vm - sn) + (t_bs[j] if t_bs is not None else 0.0)) >= req:
                        out.append(elig[j]["ck"])
                        used[j] = True
                        n_ins += 1
                        placed = True
                        break
            if not placed:
                out.append(db_keys[di])
                di += 1

    fk = out[:25]
    if not allow_r1:
        assert fk[0] == db_keys[0]
    return fk, n_ins, n_r1


# ---------------------------------------------------------------------------
# Strict Double-Nested Non-Negative Logistic Placement Gate (Family B2b)
# ---------------------------------------------------------------------------

def _extract_r1_feat_vec(item: Mapping[str, Any], tier: str) -> np.ndarray:
    v0 = item["elig"][0]
    lm = float(item["lm"])
    dmax = float(item["dmax_n"])
    m_cv2 = (v0["vn"] - dmax) if (math.isfinite(v0["vn"]) and math.isfinite(dmax)) else -10.0
    gap_sc = max(0.0, min(v0["gap_sc"], 8.0))
    p2_pos = max(0.0, min(v0["sc"] - 5.0, 8.0))
    ps = v0["ps"]
    l1np = v0["l1np"]
    dg2_weak = float(item["dg2_weak"])
    neg_lm = 0.80 - lm

    feats = [m_cv2 / 3.0, gap_sc / 3.0, p2_pos / 3.0, ps, l1np / 2.0, dg2_weak / 0.25, neg_lm / 0.40]
    if tier == "tier1_ana":
        fin_da = [x for x in item["db_ana"] if math.isfinite(x)]
        dmax_ana = max(fin_da) if fin_da else float("nan")
        m_ana = (v0["ana"] - dmax_ana) if (math.isfinite(v0["ana"]) and math.isfinite(dmax_ana)) else 0.0
        feats.append(m_ana / 2.0)
    elif tier == "tier0_minimal":
        feats = [m_cv2 / 3.0, gap_sc / 3.0, p2_pos / 3.0, ps, dg2_weak / 0.25]
    elif tier == "tier1_minimal":
        fin_da = [x for x in item["db_ana"] if math.isfinite(x)]
        dmax_ana = max(fin_da) if fin_da else float("nan")
        m_ana = (v0["ana"] - dmax_ana) if (math.isfinite(v0["ana"]) and math.isfinite(dmax_ana)) else 0.0
        feats = [m_cv2 / 3.0, m_ana / 2.0, gap_sc / 3.0, p2_pos / 3.0, ps, dg2_weak / 0.25]
    return np.asarray(feats, dtype=np.float64)


def _fit_nonneg_logreg(X: np.ndarray, y: np.ndarray, *, l2: float = 0.5) -> tuple[np.ndarray, float]:
    n, d = X.shape
    n_pos = max(1, int(np.sum(y == 1)))
    n_neg = max(1, int(np.sum(y == 0)))
    sw = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)

    def _loss_grad(theta: np.ndarray):
        w = theta[:d]
        b = theta[d]
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -float(np.sum(sw * (y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))))
        loss += 0.5 * l2 * float(np.sum(w * w))
        diff = sw * (p - y)
        gw = X.T @ diff + l2 * w
        gb = float(np.sum(diff))
        return loss, np.r_[gw, gb]

    bounds = [(0.0, 10.0)] * d + [(-20.0, 20.0)]
    th0 = np.zeros(d + 1, dtype=np.float64)
    th0[0] = 1.0
    res = minimize(_loss_grad, th0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 200})
    w = np.maximum(res.x[:d], 0.0)
    scale = max(float(w[0]), 0.1)
    return w / scale, float(res.x[d]) / scale


# ---------------------------------------------------------------------------
# Fast Evaluator & Strict Nested OOF Selector
# ---------------------------------------------------------------------------

def eval_cache_slice(cache: Sequence[Mapping[str, Any]], idxs: np.ndarray, fn, prm: Mapping[str, Any]):
    n = len(idxs)
    mrr = np.empty(n, dtype=np.float64)
    r1 = np.empty(n, dtype=bool)
    n_ins = 0
    n_r1 = 0
    for j, idx in enumerate(idxs.tolist()):
        it = cache[idx]
        if not it["elig"]:
            mrr[j] = it["base_mrr"]
            r1[j] = it["base_r1"]
            continue
        fk, ni, nr1 = fn(it, prm)
        tset = it["tset"]
        val = 0.0
        for rk, k in enumerate(fk, 1):
            if k in tset:
                val = 1.0 / float(rk)
                break
        mrr[j] = val
        r1[j] = bool(fk and fk[0] in tset)
        if ni > 0:
            n_ins += 1
            n_r1 += nr1
    return mrr, r1, n_ins, n_r1


def eval_np_by_fold(np_cache: Sequence[Mapping[str, Any]], fn, prm_by_fold: Mapping[str, Mapping[str, Any]]) -> np.ndarray:
    arr = np.zeros(len(np_cache), dtype=np.float64)
    for i, it in enumerate(np_cache):
        if not it["elig"]:
            arr[i] = it["base_mrr"]
            continue
        fk, _, _ = fn(it, prm_by_fold[it["fold"]])
        tset = it["tset"]
        arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
    return arr


def run_strict_nested_oof_grid(
    name: str,
    grid: Sequence[dict[str, Any]],
    fn,
    fallback_prm: Mapping[str, Any],
    out_cache: Sequence[Mapping[str, Any]],
    in_caches: Mapping[str, Sequence[Mapping[str, Any]]],
    np3a_cache: Sequence[Mapping[str, Any]],
    np3b_cache: Sequence[Mapping[str, Any]],
    obs: Sequence[Mapping[str, Any]],
    ref_t20_out: np.ndarray,
    ref_t20_in: Mapping[str, np.ndarray],
    ref_t30_out: np.ndarray,
    ref_t20_np3a: np.ndarray,
    ref_t20_np3b: np.ndarray,
    base_mrr: np.ndarray,
    base_r1: np.ndarray,
    m7_weights: Mapping[str, float],
    uniq_folds: Sequence[str],
) -> dict[str, Any]:
    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)

    cmrr = np.zeros(len(obs), dtype=np.float64)
    cr1 = np.zeros(len(obs), dtype=bool)
    picked: dict[str, dict[str, Any]] = {}
    tot_ins = 0
    tot_r1 = 0

    for f_out in uniq_folds:
        tr_idx = np.flatnonzero(folds != f_out)
        te_idx = np.flatnonzero(folds == f_out)
        if len(grid) == 1:
            best_p = dict(grid[0])
        else:
            tr_st = strata[tr_idx]
            tr_ds = ds_arr[tr_idx]
            tr_ref = ref_t20_in[f_out][tr_idx]
            tr_base = base_mrr[tr_idx]
            tr_br1 = base_r1[tr_idx]
            best_p = dict(fallback_prm)
            best_sc = -1e9
            for prm in grid:
                m_tr, r1_tr, _, _ = eval_cache_slice(in_caches[f_out], tr_idx, fn, prm)
                met = W26C_S2.quick_metrics_vs_ref(m_tr, tr_ref, tr_base, r1_tr, tr_br1, tr_st, tr_ds, m7_weights)
                if met["h1"] > 1e-12:
                    continue
                if met["ev_vs_ref"] < -0.0002 or met["ev_vs_base"] < -0.0002:
                    continue
                if met["tb_vs_ref"] < -1e-9 or met["tb_vs_base"] < -1e-9:
                    continue
                if met["c1_vs_ref"] < -0.0002:
                    continue
                if met["c2b_vs_ref"] < -0.0001:
                    continue
                if met["m7"] > best_sc:
                    best_sc = met["m7"]
                    best_p = dict(prm)
        picked[f_out] = best_p
        m_te, r1_te, ni, nr1 = eval_cache_slice(out_cache, te_idx, fn, best_p)
        cmrr[te_idx] = m_te
        cr1[te_idx] = r1_te
        tot_ins += ni
        tot_r1 += nr1

    met20 = W26C_S2.quick_metrics_vs_ref(cmrr, ref_t20_out, base_mrr, cr1, base_r1, strata, ds_arr, m7_weights)
    met30 = W26C_S2.quick_metrics_vs_ref(cmrr, ref_t30_out, base_mrr, cr1, base_r1, strata, ds_arr, m7_weights)
    np3a = eval_np_by_fold(np3a_cache, fn, picked)
    np3b = eval_np_by_fold(np3b_cache, fn, picked)
    h1_cnt = int(np.sum(base_r1 & (~cr1)))
    return {
        "name": name,
        "m7": round(met20["m7"], 5),
        "d_vs_t30": round(met30["d_vs_ref"], 5),
        "d_vs_t20": round(met20["d_vs_ref"], 5),
        "Ev_vs_t20": round(met20["ev_vs_ref"], 5),
        "Ev_vs_base": round(met20["ev_vs_base"], 5),
        "TB_vs_t20": round(met20["tb_vs_ref"], 5),
        "C1_vs_t20": round(met20["c1_vs_ref"], 5),
        "C2A_vs_t20": round(met20["c2a_vs_ref"], 5),
        "C2B_vs_t20": round(met20["c2b_vs_ref"], 5),
        "C3A_vs_t20": round(met20["c3a_vs_ref"], 5),
        "C3B_vs_t20": round(met20["c3b_vs_ref"], 5),
        "d_NP3A_vs_t20": round(float(np3a.mean() - ref_t20_np3a.mean()), 5),
        "d_NP3B_vs_t20": round(float(np3b.mean() - ref_t20_np3b.mean()), 5),
        "h1_cnt": h1_cnt,
        "n_ins": tot_ins,
        "n_r1": tot_r1,
        "picked": picked,
    }


def run_b2b_logreg_double_nested_oof(
    name: str,
    tier: str,
    *,
    l2: float,
    cliff_buf: float,
    r1_lib_gate: float,
    delta_r2: float,
    delta_tail: float,
    mkey_tail: str,
    non_blocking: bool,
    out_cache: Sequence[Mapping[str, Any]],
    in_caches: Mapping[str, Sequence[Mapping[str, Any]]],
    np3a_cache: Sequence[Mapping[str, Any]],
    np3b_cache: Sequence[Mapping[str, Any]],
    obs: Sequence[Mapping[str, Any]],
    ref_t20_out: np.ndarray,
    ref_t30_out: np.ndarray,
    ref_t20_np3a: np.ndarray,
    ref_t20_np3b: np.ndarray,
    base_mrr: np.ndarray,
    base_r1: np.ndarray,
    m7_weights: Mapping[str, float],
    uniq_folds: Sequence[str],
) -> dict[str, Any]:
    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)

    cmrr = np.zeros(len(obs), dtype=np.float64)
    cr1 = np.zeros(len(obs), dtype=bool)
    models_by_fold: dict[str, dict[str, Any]] = {}
    tot_ins = 0
    tot_r1 = 0

    for f_out in uniq_folds:
        in_c = in_caches[f_out]
        X_tr, y_tr, f_tr = [], [], []
        for idx in np.flatnonzero(folds != f_out).tolist():
            it = in_c[idx]
            if not it["elig"] or it["lm"] >= r1_lib_gate:
                continue
            v0_true = it["elig"][0]["ck"] in it["tset"] and it["db_truth_rk"] != 1
            db1_true = it["db_truth_rk"] == 1
            if v0_true or db1_true:
                X_tr.append(_extract_r1_feat_vec(it, tier))
                y_tr.append(1 if v0_true else 0)
                f_tr.append(it["fold"])
        X_tr_a = np.asarray(X_tr, dtype=np.float64)
        y_tr_a = np.asarray(y_tr, dtype=np.int64)
        f_tr_a = np.asarray(f_tr, dtype=object)

        inner_db1_scores = []
        for f_in in uniq_folds:
            if f_in == f_out:
                continue
            m_tr_in = f_tr_a != f_in
            m_va_in = (f_tr_a == f_in) & (y_tr_a == 0)
            if int(y_tr_a[m_tr_in].sum()) >= 3 and m_va_in.any():
                w_in, _ = _fit_nonneg_logreg(X_tr_a[m_tr_in], y_tr_a[m_tr_in], l2=l2)
                inner_db1_scores.extend((X_tr_a[m_va_in] @ w_in).tolist())
        w_out, _ = _fit_nonneg_logreg(X_tr_a, y_tr_a, l2=l2)
        max_db1_in = float(np.max(inner_db1_scores)) if inner_db1_scores else 5.0
        max_db1_tr = float(np.max(X_tr_a[y_tr_a == 0] @ w_out)) if (y_tr_a == 0).any() else 5.0
        tau_r1 = max(max_db1_in, max_db1_tr) + cliff_buf
        models_by_fold[f_out] = {"w": w_out, "tau_r1": tau_r1}

        te_idx = np.flatnonzero(folds == f_out)
        for idx in te_idx.tolist():
            it = out_cache[idx]
            if not it["elig"]:
                cmrr[idx] = it["base_mrr"]
                cr1[idx] = it["base_r1"]
                continue
            fire_r1 = (it["lm"] < r1_lib_gate) and (float(_extract_r1_feat_vec(it, tier) @ w_out) >= tau_r1)
            prm_run = {
                "allow_r1": fire_r1, "r1_lib_gate": 1.0, "tau1": -1e9,
                "mkey": mkey_tail, "delta_r2": delta_r2, "delta_r3": delta_tail, "delta_tail": delta_tail,
                "non_blocking": non_blocking, "k_max": 25,
            }
            fk, ni, nr1 = place_sufmax_v2(it, prm_run)
            tset = it["tset"]
            cmrr[idx] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
            cr1[idx] = bool(fk and fk[0] in tset)
            if ni > 0:
                tot_ins += 1
                tot_r1 += nr1

    def _eval_np_lr(nc):
        arr = np.zeros(len(nc), dtype=np.float64)
        for i, it in enumerate(nc):
            if not it["elig"]:
                arr[i] = it["base_mrr"]
                continue
            md = models_by_fold[it["fold"]]
            fire_r1 = (it["lm"] < r1_lib_gate) and (float(_extract_r1_feat_vec(it, tier) @ md["w"]) >= md["tau_r1"])
            fk, _, _ = place_sufmax_v2(it, {
                "allow_r1": fire_r1, "r1_lib_gate": 1.0, "tau1": -1e9,
                "mkey": mkey_tail, "delta_r2": delta_r2, "delta_r3": delta_tail, "delta_tail": delta_tail,
                "non_blocking": non_blocking, "k_max": 25,
            })
            tset = it["tset"]
            arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
        return arr

    np3a = _eval_np_lr(np3a_cache)
    np3b = _eval_np_lr(np3b_cache)
    met20 = W26C_S2.quick_metrics_vs_ref(cmrr, ref_t20_out, base_mrr, cr1, base_r1, strata, ds_arr, m7_weights)
    met30 = W26C_S2.quick_metrics_vs_ref(cmrr, ref_t30_out, base_mrr, cr1, base_r1, strata, ds_arr, m7_weights)
    w_mean = np.mean([models_by_fold[f]["w"] for f in uniq_folds], axis=0)
    tau_mean = float(np.mean([models_by_fold[f]["tau_r1"] for f in uniq_folds]))
    return {
        "name": name,
        "m7": round(met20["m7"], 5),
        "d_vs_t30": round(met30["d_vs_ref"], 5),
        "d_vs_t20": round(met20["d_vs_ref"], 5),
        "Ev_vs_t20": round(met20["ev_vs_ref"], 5),
        "Ev_vs_base": round(met20["ev_vs_base"], 5),
        "TB_vs_t20": round(met20["tb_vs_ref"], 5),
        "C1_vs_t20": round(met20["c1_vs_ref"], 5),
        "C2A_vs_t20": round(met20["c2a_vs_ref"], 5),
        "C2B_vs_t20": round(met20["c2b_vs_ref"], 5),
        "C3A_vs_t20": round(met20["c3a_vs_ref"], 5),
        "C3B_vs_t20": round(met20["c3b_vs_ref"], 5),
        "d_NP3A_vs_t20": round(float(np3a.mean() - ref_t20_np3a.mean()), 5),
        "d_NP3B_vs_t20": round(float(np3b.mean() - ref_t20_np3b.mean()), 5),
        "h1_cnt": int(np.sum(base_r1 & (~cr1))),
        "n_ins": tot_ins,
        "n_r1": tot_r1,
        "mean_w": [round(float(x), 4) for x in w_mean.tolist()],
        "mean_tau": round(tau_mean, 4),
    }


def main() -> int:
    t0 = time.time()
    ctx = W26C_S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    uniq_folds = ctx["uniq_folds"]
    luts_rb = ctx["w24b_sys"]["regime_blind_oof"]

    db_rich = W27A_S1.build_rich_db_channel_luts()
    db_ch = db_rich["db_ch_luts"]

    top25_u2 = pd.read_parquet(W27A_S1.W24B_TOP25_PQ)
    w24b_neural_raw = pd.read_parquet(W27A_S1.W24B_NEURAL_PQ)
    db_anc = PU.build_db_neural_anchors()
    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    v_rich = build_virtual_rich_lookup(top25_u2, w24b_neural)

    log("Building rich obs + NP caches with precomputed matched channels...")
    out_cache = build_rich_obs_cache(obs, bd, luts_rb["out_luts"], db_ch, v_rich, is_in_lut=False)
    in_caches = {
        f: build_rich_obs_cache(obs, bd, luts_rb["in_luts"], db_ch, v_rich, is_in_lut=True, fold_for_in=f)
        for f in uniq_folds
    }
    np3a_cache = build_rich_np_cache(bd["np_c3"]["np_3a"], "3a", luts_rb["out_luts"], db_ch, v_rich)
    np3b_cache = build_rich_np_cache(bd["np_c3"]["np_3b"], "3b", luts_rb["out_luts"], db_ch, v_rich)

    all_idx = np.arange(len(obs), dtype=np.int64)
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)

    p_t30 = {"allow_r1": True, "r1_lib_gate": 0.60, "tau1": 3.0, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25, "mkey": "cv2"}
    p_t20 = {"allow_r1": True, "r1_lib_gate": 0.60, "tau1": 2.0, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25, "mkey": "cv2"}
    ref_t30_out, _, _, _ = eval_cache_slice(out_cache, all_idx, place_sufmax_v2, p_t30)
    ref_t20_out, _, _, _ = eval_cache_slice(out_cache, all_idx, place_sufmax_v2, p_t20)
    ref_t20_in = {f: eval_cache_slice(in_caches[f], all_idx, place_sufmax_v2, p_t20)[0] for f in uniq_folds}
    ref_t20_np3a = eval_np_by_fold(np3a_cache, place_sufmax_v2, {f: p_t20 for f in uniq_folds})
    ref_t20_np3b = eval_np_by_fold(np3b_cache, place_sufmax_v2, {f: p_t20 for f in uniq_folds})
    m30 = W26C_S2.quick_metrics_vs_ref(ref_t30_out, ref_t30_out, base_mrr, np.zeros_like(base_r1), base_r1, strata, ds_arr, m7_weights)
    m20 = W26C_S2.quick_metrics_vs_ref(ref_t20_out, ref_t20_out, base_mrr, np.zeros_like(base_r1), base_r1, strata, ds_arr, m7_weights)
    log(f"  [PARITY] place_sufmax_v2 t30={m30['m7']:.5f} (0.51623), t20={m20['m7']:.5f} (0.51686)")
    assert abs(m30["m7"] - 0.51623) < 1e-5 and abs(m20["m7"] - 0.51686) < 1e-5

    def _log_row(r: Mapping[str, Any]) -> None:
        log(
            f"  {r['name']:28s} | m7={r['m7']:.5f} (d_t30={r['d_vs_t30']:+.5f} d_t20={r['d_vs_t20']:+.5f}) | "
            f"Ev={r['Ev_vs_t20']:+.5f} TB={r['TB_vs_t20']:+.5f} C1={r['C1_vs_t20']:+.5f} C2B={r['C2B_vs_t20']:+.5f} "
            f"C3A={r['C3A_vs_t20']:+.5f} C3B={r['C3B_vs_t20']:+.5f} | "
            f"NP3A={r['d_NP3A_vs_t20']:+.5f} NP3B={r['d_NP3B_vs_t20']:+.5f} | H1={r['h1_cnt']:2d} r1={r['n_r1']:3d}"
        )

    results = []
    log("\n=== Arm B Strict Double-Nested 5-Fold OOF Sweep (Virtual-vs-DB Placement `sufmax_v2`) ===")

    # 1. Family B1a (Tier-0 matched FIORA/GLACIER extra weight inside sufmax)
    g_b1a = [
        {**p_t20, "mkey": mk, "tau1": t1, "delta_r2": d2, "delta_tail": dt, "delta_r3": dt}
        for mk in ("cv2", "t0_fi05", "t0_fi10", "t0_gf05", "t0_gf10")
        for t1 in (1.5, 2.0, 2.5, 3.0)
        for d2 in (1.5, 2.0)
        for dt in (0.25, 0.5)
    ]
    r = run_strict_nested_oof_grid("B1a_T0_matched_g2fi_OOF", g_b1a, place_sufmax_v2, p_t20, out_cache, in_caches, np3a_cache, np3b_cache, obs, ref_t20_out, ref_t20_in, ref_t30_out, ref_t20_np3a, ref_t20_np3b, base_mrr, base_r1, m7_weights, uniq_folds)
    results.append(r); _log_row(r)

    # 2. Family B1b (Tier-1 exact matched F7-AnaCross inside sufmax!)
    g_b1b = [
        {**p_t20, "mkey": mk, "tau1": t1, "delta_r2": d2, "delta_tail": dt, "delta_r3": dt}
        for mk in ("cv2", "ana025", "ana050", "ana075", "ana100", "ana125")
        for t1 in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
        for d2 in (1.5, 2.0)
        for dt in (0.25, 0.5, 0.75)
    ]
    r = run_strict_nested_oof_grid("B1b_T1_matched_ana_OOF", g_b1b, place_sufmax_v2, p_t20, out_cache, in_caches, np3a_cache, np3b_cache, obs, ref_t20_out, ref_t20_in, ref_t30_out, ref_t20_np3a, ref_t20_np3b, base_mrr, base_r1, m7_weights, uniq_folds)
    results.append(r); _log_row(r)

    for mk in ("ana025", "ana050", "ana075", "ana100", "ana050_h2_05", "ana050_gf05"):
        g_m = [
            {**p_t20, "mkey": mk, "tau1": t1, "delta_r2": d2, "delta_tail": dt, "delta_r3": dt}
            for t1 in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
            for d2 in (1.5, 2.0, 2.5)
            for dt in (0.25, 0.5, 0.75)
        ]
        r = run_strict_nested_oof_grid(f"B1_T1_{mk}_OOF", g_m, place_sufmax_v2, p_t20, out_cache, in_caches, np3a_cache, np3b_cache, obs, ref_t20_out, ref_t20_in, ref_t30_out, ref_t20_np3a, ref_t20_np3b, base_mrr, base_r1, m7_weights, uniq_folds)
        results.append(r); _log_row(r)

    # 3. Family B2a (Tier-0 Individual Monotone Class-3 Evidence Bonuses — Clean 2-Param Ablations!)
    for tag, key, vals in (
        ("B2a_T0_gap_p2_OOF", "a_gap", (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)),
        ("B2a_T0_score_p2_OOF", "a_p2", (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)),
        ("B2a_T0_ps_max_OOF", "a_ps", (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)),
        ("B2a_T0_npar_OOF", "a_np", (0.0, 0.3, 0.6, 1.0, 1.5)),
        ("B2a_T0_d0_g2_weak_OOF", "a_dg2", (0.0, 2.0, 4.0, 6.0, 8.0)),
    ):
        g_one = [
            {**p_t20, key: v, "tau1": t1, "apply_bonus_tail": abt}
            for v in vals
            for t1 in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0)
            for abt in (False, True)
        ]
        r = run_strict_nested_oof_grid(tag, g_one, place_sufmax_v2, p_t20, out_cache, in_caches, np3a_cache, np3b_cache, obs, ref_t20_out, ref_t20_in, ref_t30_out, ref_t20_np3a, ref_t20_np3b, base_mrr, base_r1, m7_weights, uniq_folds)
        results.append(r); _log_row(r)

    # 4. Family B2a-lib (Tier-0 Continuous Library Penalty + Soft r1_lib_gate up to 0.70/0.80!)
    g_lib = [
        {**p_t20, "a_lib": al, "r1_lib_gate": lg, "tau1": t1}
        for al in (0.0, 2.0, 4.0, 6.0, 8.0)
        for lg in (0.60, 0.70, 0.80)
        for t1 in (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
    ]
    r = run_strict_nested_oof_grid("B2a_T0_cont_lib_OOF", g_lib, place_sufmax_v2, p_t20, out_cache, in_caches, np3a_cache, np3b_cache, obs, ref_t20_out, ref_t20_in, ref_t30_out, ref_t20_np3a, ref_t20_np3b, base_mrr, base_r1, m7_weights, uniq_folds)
    results.append(r); _log_row(r)

    # 5. Family B2a-combo (Tier-0 Clean 3-signal combo: gap_p2 + score_p2 + d0_g2_weak!)
    g_combo_t0 = [
        {**p_t20, "a_gap": ag, "a_p2": ap, "a_dg2": ad, "tau1": t1}
        for ag in (0.0, 0.3, 0.6)
        for ap in (0.0, 0.3, 0.6)
        for ad in (0.0, 3.0, 6.0)
        for t1 in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
    ]
    r = run_strict_nested_oof_grid("B2a_T0_combo_R1_OOF", g_combo_t0, place_sufmax_v2, p_t20, out_cache, in_caches, np3a_cache, np3b_cache, obs, ref_t20_out, ref_t20_in, ref_t30_out, ref_t20_np3a, ref_t20_np3b, base_mrr, base_r1, m7_weights, uniq_folds)
    results.append(r); _log_row(r)

    # 6. Family B2a-tail (Tier-0 R2..25 tail bonuses!)
    g_tail_t0 = [
        {**p_t20, "a_p2_t": apt, "a_ps_t": apst, "delta_r2": d2, "delta_tail": dt, "delta_r3": dt}
        for apt in (0.0, 0.25, 0.5)
        for apst in (0.0, 0.5, 1.0)
        for d2 in (1.5, 2.0, 2.5)
        for dt in (0.5, 0.75, 1.0)
    ]
    r = run_strict_nested_oof_grid("B2a_T0_tail_bonus_OOF", g_tail_t0, place_sufmax_v2, p_t20, out_cache, in_caches, np3a_cache, np3b_cache, obs, ref_t20_out, ref_t20_in, ref_t30_out, ref_t20_np3a, ref_t20_np3b, base_mrr, base_r1, m7_weights, uniq_folds)
    results.append(r); _log_row(r)

    # 7. Family B3 (Non-blocking two-pointer merge + Multi-virtual R1!)
    g_b3_nb = [
        {**p_t20, "non_blocking": True, "tau1": t1, "delta_r2": d2, "delta_r3": d3, "delta_tail": dt}
        for t1 in (2.0, 2.5)
        for d2 in (1.5, 2.0, 2.5)
        for d3 in (0.5, 1.0, 1.5)
        if d3 <= d2
        for dt in (0.25, 0.5, 0.75)
        if dt <= d3
    ]
    r = run_strict_nested_oof_grid("B3a_T0_nonblock_OOF", g_b3_nb, place_sufmax_v2, p_t20, out_cache, in_caches, np3a_cache, np3b_cache, obs, ref_t20_out, ref_t20_in, ref_t30_out, ref_t20_np3a, ref_t20_np3b, base_mrr, base_r1, m7_weights, uniq_folds)
    results.append(r); _log_row(r)

    g_b3_r1m2 = [
        {**p_t20, "r1_max": 2, "tau1": t1, "tau1_2nd": t12, "non_blocking": nb}
        for t1 in (2.0, 2.5, 3.0)
        for t12 in (2.0, 2.5, 3.0, 4.0)
        if t12 >= t1
        for nb in (False, True)
    ]
    r = run_strict_nested_oof_grid("B3b_T0_multiR1_OOF", g_b3_r1m2, place_sufmax_v2, p_t20, out_cache, in_caches, np3a_cache, np3b_cache, obs, ref_t20_out, ref_t20_in, ref_t30_out, ref_t20_np3a, ref_t20_np3b, base_mrr, base_r1, m7_weights, uniq_folds)
    results.append(r); _log_row(r)

    # 8. Family B2b (Strict Double-Nested Non-Negative Logistic Gate — Tier-0 AND Tier-1 with cliff buffer!)
    for tier, mkt in (("tier0", "cv2"), ("tier0_minimal", "cv2"), ("tier1_ana", "cv2"), ("tier1_ana", "ana050"), ("tier1_minimal", "ana050")):
        for lg in (0.60, 0.75):
            for buf in (0.0, 0.20, 0.40, 0.60):
                tag = f"B2b_{tier[:6]}_{mkt}_lg{int(lg*100)}_b{int(buf*100):02d}"
                r = run_b2b_logreg_double_nested_oof(
                    tag, tier, l2=0.5, cliff_buf=buf, r1_lib_gate=lg,
                    delta_r2=2.0, delta_tail=0.5, mkey_tail=mkt, non_blocking=False,
                    out_cache=out_cache, in_caches=in_caches, np3a_cache=np3a_cache, np3b_cache=np3b_cache,
                    obs=obs, ref_t20_out=ref_t20_out, ref_t30_out=ref_t30_out,
                    ref_t20_np3a=ref_t20_np3a, ref_t20_np3b=ref_t20_np3b,
                    base_mrr=base_mrr, base_r1=base_r1, m7_weights=m7_weights, uniq_folds=uniq_folds,
                )
                results.append(r); _log_row(r)

    safe = [r for r in results if r["h1_cnt"] == 0 and r["Ev_vs_base"] >= -0.0002 and r["TB_vs_t20"] >= -1e-9 and r["C1_vs_t20"] >= -0.0002]
    safe.sort(key=lambda x: x["d_vs_t20"], reverse=True)
    log("\n=== Top 10 Zero-H1 Arm B Placers (Strict Nested 5-Fold OOF vs w26c_t20=0.51686) ===")
    for r in safe[:10]:
        _log_row(r)
        if "picked" in r:
            log(f"    picked folds: {r['picked']}")
        elif "mean_w" in r:
            log(f"    mean_w={r['mean_w']} mean_tau={r['mean_tau']}")

    out_p = RES_DIR / "step3_armB_placer_oof.json"
    out_p.write_text(json.dumps({"results": results, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved {out_p} in {round(time.time() - t0, 1)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
