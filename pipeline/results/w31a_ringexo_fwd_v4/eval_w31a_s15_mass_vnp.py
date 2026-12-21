#!/usr/bin/env python3
"""Wave 31A Stage-1.5 — 0-CU `mass_vnp U3_B2_bio` Standalone & Coupled `boardsim_ac dev_2_3` Eval.

Evaluates BOTH:
  - Adding Stage-1.5 `RingExo-416` (`nl_hybrid`, `hybrid`, `entropy`, `cosine`) directly into
    `w30a U3_B2_bio` Class-3 `C1_centered` (nested 5-fold OOF, `w >= 0`, `0%` prior shrinkage), AND
  - Full **4-way forward physics ensemble (`GLACIER v2 + FIORA v2 + FIORA-G3 S1.5 + RingExo-416 S1.5`)**
    inside `C1_centered` and matched Tier-0 forward placement gates (`KEEP1 r2r3_t30` raw/matched,
    `sufmax2_k1`, `flag`, `frnt`, `t275`) on BOTH `base_0501` (PRIMARY) and `base_0501_w22b`.

Reports exact 8/8 `w30a U3_B2_bio` baseline parity BEFORE adding any new model, plus `canon_m7`,
`probe2_honest_canon_m7`, `Class 2A`/`Class 2B` in-shortlist vs pre-shortlist decomposition,
`m6_sub1`, `H_top1`, `Enveda`, `TIMS Bench`, `NP-637`, and paired `n_boot = 10,000` cluster-bootstrap
CIs vs BOTH `w30a_b2_baseline` AND `w29a` 3-way (`GLACIER v2 + FIORA v2 + FIORA-G3 S1.5`).

Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1` overlap.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_diagnostics as P2D  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_coupled_boardsim as P2E  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_w27a_coupling as W27C  # noqa: E402

W30A_ROOT = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns")
W30A_BUILD = W30A_ROOT / "build" / "w30a_u3_clean_np_rxns"
W30A_MANIFEST = W30A_ROOT / "pipeline" / "results" / "w30a_u3_clean_np_rxns" / "phase2_cache_manifest.json"

W29A_VNP_DIR = Path("/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/mass_vnp")
DEFAULT_FG3_VNP_SCORES = W29A_VNP_DIR / "top25_U3_B2_bio_fg3_s15_dev23.parquet"
DEFAULT_FG3_DB_SCORES = W29A_VNP_DIR / "dev23_db_shortlist_fg3_s15.parquet"

DEFAULT_RX_VNP_SCORES = OUT / "w31a_ringexo_fwd_v4" / "colab_out_s15" / "mass_vnp" / "top25_U3_B2_bio_ringexo_s15_dev23.parquet"
DEFAULT_RX_DB_SCORES = OUT / "w31a_ringexo_fwd_v4" / "colab_out_s15" / "mass_vnp" / "dev23_db_shortlist_ringexo_s15.parquet"
DEFAULT_OUT = Path(__file__).resolve().parent / "eval_mass_vnp_s15_report.json"

# Exact verified `w30a` `U3_B2_bio_oof` baseline targets (`phase2_w27a_coupled_report.json`)
EXPECTED_W30A_B2_OOF: dict[str, dict[str, float]] = {
    "base_0501": {
        "v2_u2_c1_sufmax2_k1": 0.51086,
        "v2_u2_c1_sufmax2_flag": 0.51570,
        "v2_u2_c1_sufmax2_frnt": 0.51579,
        "v2_u2_c1_sufmax2_t275": 0.51562,
    },
    "base_0501_w22b": {
        "v2_u2_c1_sufmax2_k1": 0.51503,
        "v2_u2_c1_sufmax2_flag": 0.51987,
        "v2_u2_c1_sufmax2_frnt": 0.51997,
        "v2_u2_c1_sufmax2_t275": 0.51979,
    },
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _resolve_manifest_path(manifest: Mapping[str, Any], key: str) -> Path:
    ent = manifest["files"][key]
    p = Path(ent["path"])
    if not p.is_file():
        raise FileNotFoundError(f"Manifest entry {key!r} missing at {p}")
    return p


def _build_db_model_luts(
    db_scores_pq: Path,
    col_map: Mapping[str, str],
) -> dict[str, dict[tuple[str, str], dict[str, float]]]:
    """Build exact Tier-0 DB score LUTs per `(dataset, molecule_id)` -> `key` (max across duplicate rows)."""
    cols = ["dataset", "molecule_id", "key", "orig_row", *col_map.values()]
    df = pq.read_table(db_scores_pq, columns=cols).to_pandas()
    out: dict[str, dict[tuple[str, str], dict[str, float]]] = {k: {} for k in col_map}
    for (ds, mid), grp in df.groupby(["dataset", "molecule_id"], sort=False):
        dm = (str(ds), str(mid))
        best_by_k: dict[str, dict[str, float]] = {k: {} for k in col_map}
        keys = grp["key"].astype(str).tolist()
        arrs = {k: grp[c].to_numpy(dtype=np.float64) for k, c in col_map.items()}
        for idx, ck in enumerate(keys):
            for k, arr in arrs.items():
                v = float(arr[idx])
                cur = best_by_k[k].get(ck)
                if cur is None or (math.isfinite(v) and (not math.isfinite(cur) or v > cur)):
                    best_by_k[k][ck] = v
        for k in col_map:
            out[k][dm] = best_by_k[k]
    return out


def _attach_models_to_c1_tables(
    sub_by_cond: Mapping[str, pd.DataFrame],
    rx_df: pd.DataFrame | None,
    fg3_df: pd.DataFrame | None,
) -> dict[str, pd.DataFrame]:
    """Merge Stage-1.5 `RingExo-416` and `FIORA-G3` scores onto `U3_B2_bio` `C1` tables."""
    rx_m = (
        rx_df[
            ["dataset", "molecule_id", "smiles", "ringexo_s15_hybrid", "ringexo_s15_nl_hybrid", "ringexo_s15_entropy", "ringexo_s15_cosine"]
        ].drop_duplicates(["dataset", "molecule_id", "smiles"], keep="first")
        if rx_df is not None
        else None
    )
    fg3_m = (
        fg3_df[
            ["dataset", "molecule_id", "smiles", "fg3_s15_hybrid", "fg3_s15_entropy", "fg3_s15_cosine"]
        ].drop_duplicates(["dataset", "molecule_id", "smiles"], keep="first")
        if fg3_df is not None
        else None
    )

    out: dict[str, pd.DataFrame] = {}
    for cond, sub in sub_by_cond.items():
        m = sub.copy()
        q_int = m["query_idx"].to_numpy(dtype=np.int64)
        if rx_m is not None:
            m = m.merge(rx_m, on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
            n_miss = int(m["ringexo_s15_hybrid"].isna().sum())
            if n_miss > 0:
                raise AssertionError(f"Missing ringexo_s15 scores on {n_miss} rows in cond={cond}!")
            m["c_rx_nl_hyb"] = W27C._centered_within_mol(m["ringexo_s15_nl_hybrid"].to_numpy(dtype=np.float64), q_int, 0.10)
            m["c_rx_hyb"] = W27C._centered_within_mol(m["ringexo_s15_hybrid"].to_numpy(dtype=np.float64), q_int, 0.10)
            m["c_rx_ent"] = W27C._centered_within_mol(m["ringexo_s15_entropy"].to_numpy(dtype=np.float64), q_int, 0.10)
            m["c_rx_cos"] = W27C._centered_within_mol(m["ringexo_s15_cosine"].to_numpy(dtype=np.float64), q_int, 0.10)
        else:
            for c in ("ringexo_s15_hybrid", "ringexo_s15_nl_hybrid", "ringexo_s15_entropy", "ringexo_s15_cosine"):
                m[c] = np.nan

        if fg3_m is not None:
            m = m.merge(fg3_m, on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
            n_miss = int(m["fg3_s15_hybrid"].isna().sum())
            if n_miss > 0:
                raise AssertionError(f"Missing fg3_s15 scores on {n_miss} rows in cond={cond}!")
            m["c_fg3_ent"] = W27C._centered_within_mol(m["fg3_s15_entropy"].to_numpy(dtype=np.float64), q_int, 0.10)
            m["c_fg3_hyb"] = W27C._centered_within_mol(m["fg3_s15_hybrid"].to_numpy(dtype=np.float64), q_int, 0.10)
            m["c_fg3_cos"] = W27C._centered_within_mol(m["fg3_s15_cosine"].to_numpy(dtype=np.float64), q_int, 0.10)
        else:
            for c in ("fg3_s15_hybrid", "fg3_s15_entropy", "fg3_s15_cosine"):
                m[c] = np.nan
        out[cond] = m
    return out


def _fit_c1_oof_custom(
    sub_by_cond: Mapping[str, pd.DataFrame],
    uniq_folds: Sequence[str],
    feat_cols: Sequence[str],
    *,
    l2_grid: Sequence[float] = (1e-2, 5e-2, 2e-1, 5e-1),
) -> dict[str, Any]:
    """Exact nested 5-fold OOF + inner-CV L2 non-negative ListNet fit for custom feature list."""
    sub = sub_by_cond["base"]
    X = np.nan_to_num(sub[list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
    q_ids = sub["query_idx"].to_numpy(dtype=np.int64)
    folds = sub["fold"].astype(str).to_numpy()
    is_ans = sub["is_answer"].to_numpy(dtype=bool)
    order = np.argsort(q_ids, kind="mergesort")
    qs = q_ids[order]
    seg = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
    ends = np.r_[seg[1:], len(order)]
    q_grps: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    for a, b in zip(seg.tolist(), ends.tolist()):
        rr = order[a:b]
        al = np.flatnonzero(is_ans[rr])
        if len(al) > 0 and len(al) < len(rr):
            q_grps.append((str(folds[rr[0]]), rr, al, 1.0))

    def _mrr(grps, w):
        s_tot = 0.0
        for rr, al, qw in grps:
            sc = X[rr] @ w
            ord_l = np.argsort(-sc, kind="mergesort")
            al_set = set(al.tolist())
            for rk, loc in enumerate(ord_l.tolist(), 1):
                if loc in al_set:
                    s_tot += qw / float(rk)
                    break
        return s_tot / max(len(grps), 1)

    outer_weights: dict[str, np.ndarray] = {}
    picked_l2: dict[str, float] = {}
    for f_out in uniq_folds:
        best_l2, best_in = float(l2_grid[0]), -1.0
        for l2_c in l2_grid:
            ms = []
            for f_in in uniq_folds:
                if f_in == f_out:
                    continue
                tr_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out and qf != f_in]
                va_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf == f_in]
                ms.append(_mrr(va_in, W27C._fit_linear_listnet(X, tr_in, l2=l2_c)))
            mm = float(np.mean(ms))
            if mm > best_in:
                best_in, best_l2 = mm, float(l2_c)
        picked_l2[f_out] = best_l2
        tr_out = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out]
        w_out = W27C._fit_linear_listnet(X, tr_out, l2=best_l2)
        assert bool(np.all(w_out >= 0.0)), f"Negative weight found: {w_out}"
        outer_weights[f_out] = w_out
    mean_w = np.mean([outer_weights[f] for f in uniq_folds], axis=0)
    return {
        "feat_cols": list(feat_cols),
        "outer_weights": outer_weights,
        "mean_weights": mean_w,
        "mean_weights_map": {c: round(float(v), 5) for c, v in zip(feat_cols, mean_w.tolist())},
        "picked_l2": picked_l2,
    }


def _build_c1_luts_custom(
    sub_by_cond: Mapping[str, pd.DataFrame],
    uniq_folds: Sequence[str],
    feat_cols: Sequence[str],
    weights_by_fold: Mapping[str, np.ndarray],
) -> dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]]:
    luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    for cond in ("base", "3a", "3b"):
        sub = sub_by_cond[cond]
        X = np.nan_to_num(sub[list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
        fc = sub["fold"].astype(str).to_numpy()
        sc = np.zeros(len(sub), dtype=np.float64)
        for f_out in uniq_folds:
            m = fc == f_out
            if m.any():
                sc[m] = X[m] @ np.asarray(weights_by_fold[f_out], dtype=np.float64)
        df_c = pd.DataFrame({
            "fold": fc,
            "ds": sub["dataset"].astype(str).to_numpy(),
            "mid": sub["molecule_id"].astype(str).to_numpy(),
            "ck": sub["comp_key"].astype(str).to_numpy(),
            "sc": sc,
            "sn": sub["s_neural_virt"].to_numpy(dtype=np.float64),
            "g2": sub["g2_hybrid"].to_numpy(dtype=np.float64),
            "fi": sub["fiora_hybrid"].to_numpy(dtype=np.float64),
            "fg3_ent": sub["fg3_s15_entropy"].to_numpy(dtype=np.float64),
            "fg3_hyb": sub["fg3_s15_hybrid"].to_numpy(dtype=np.float64),
            "rx_nl": sub["ringexo_s15_nl_hybrid"].to_numpy(dtype=np.float64),
            "rx_hyb": sub["ringexo_s15_hybrid"].to_numpy(dtype=np.float64),
            "rx_ent": sub["ringexo_s15_entropy"].to_numpy(dtype=np.float64),
            "nt0": sub["n_par_t0"].to_numpy(dtype=np.float64),
            "nt1": sub["n_par_t1"].to_numpy(dtype=np.float64),
            "a1": sub["any_1step_f"].to_numpy(dtype=np.float64) > 0.5,
        }).sort_values(["fold", "ds", "mid", "sc"], ascending=[True, True, True, False], kind="mergesort")
        for (f_out, dk, mk), grp in df_c.groupby(["fold", "ds", "mid"], sort=False):
            luts[str(f_out)][(cond, str(dk), str(mk))] = [
                {
                    "comp_key": str(r.ck),
                    "score_p2": float(r.sc),
                    "score_p2_oof": float(r.sc),
                    "s_neural_virt": float(r.sn),
                    "g2_hybrid": float(r.g2),
                    "fiora_hybrid": float(r.fi),
                    "fg3_ent": float(r.fg3_ent),
                    "fg3_hyb": float(r.fg3_hyb),
                    "rx_nl": float(r.rx_nl),
                    "rx_hyb": float(r.rx_hyb),
                    "rx_ent": float(r.rx_ent),
                    "n_par_t0": float(r.nt0),
                    "n_par_t1": float(r.nt1),
                    "any_1step": bool(r.a1),
                }
                for r in grp.itertuples(index=False)
            ]
    return luts


def _combine_matched_4way(
    base_val: float,
    g2_val: float,
    fi_val: float,
    fg3_val: float,
    rx_val: float,
    mg2: float,
    mfi: float,
    mfg3: float,
    mrx: float,
) -> float:
    v = float(base_val)
    if not math.isfinite(v):
        return float("nan")
    if mg2 != 0.0 and math.isfinite(float(g2_val)):
        v += mg2 * (float(g2_val) / 0.10)
    if mfi != 0.0 and math.isfinite(float(fi_val)):
        v += mfi * (float(fi_val) / 0.10)
    if mfg3 != 0.0 and math.isfinite(float(fg3_val)):
        v += mfg3 * (float(fg3_val) / 0.10)
    if mrx != 0.0 and math.isfinite(float(rx_val)):
        v += mrx * (float(rx_val) / 0.10)
    return v


def _place_r2r3_t30_keep1(
    db_keys: Sequence[str],
    db_n_raw: Sequence[float],
    db_g2: Sequence[float],
    db_fi: Sequence[float],
    db_fg3: Sequence[float],
    db_rx: Sequence[float],
    vcands: Sequence[Mapping[str, Any]],
    lib_max: float,
    sl_keys: frozenset[str],
    prm: Mapping[str, Any],
    *,
    fg3_key: str = "fg3_ent",
    rx_key: str = "rx_nl",
) -> tuple[list[str], int, int, int, int, int]:
    """Exact bit-for-bit production `0.508` KEEP1 `r2r3_t30` placement."""
    base_keys = [str(k) for k in db_keys[:25]]
    n_db = len(base_keys)
    if lib_max >= 0.80 or not vcands or n_db == 0:
        return base_keys, 0, 0, 0, 0, 0
    excl = set(base_keys) | sl_keys
    elig: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for vc in sorted(vcands, key=lambda c: float(c.get("score_p2", -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen:
            continue
        seen.add(ck)
        elig.append(vc)
    if not elig:
        return base_keys, 0, 0, 0, 0, 0

    mg2 = float(prm.get("mg2", 0.0))
    mfi = float(prm.get("mfi", 0.0))
    mfg3 = float(prm.get("mfg3", 0.0))
    mrx = float(prm.get("mrx", 0.0))
    db_n = [_combine_matched_4way(db_n_raw[i], db_g2[i], db_fi[i], db_fg3[i], db_rx[i], mg2, mfi, mfg3, mrx) for i in range(n_db)]
    v_n = [
        _combine_matched_4way(
            vc["s_neural_virt"], vc["g2_hybrid"], vc["fiora_hybrid"],
            vc.get(fg3_key, float("nan")), vc.get(rx_key, float("nan")),
            mg2, mfi, mfg3, mrx,
        )
        for vc in elig
    ]

    k2, tau2 = int(prm.get("k2", 2)), float(prm.get("tau2", 3.0))
    k3, tau3 = int(prm.get("k3", 1)), float(prm.get("tau3", 3.0))
    before_slot: dict[int, list[str]] = {}
    used_idx: set[int] = set()
    n_r2 = 0
    n_r3 = 0

    if k2 > 0 and n_db >= 2 and math.isfinite(db_n[1]):
        r2_ref = db_n[1]
        for vi, vc in enumerate(elig):
            if n_r2 >= k2:
                break
            vn = v_n[vi]
            if math.isfinite(vn) and (vn - r2_ref) >= tau2:
                before_slot.setdefault(1, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_r2 += 1
            elif n_r2 == 0:
                break

    if k3 > 0 and n_db >= 3 and math.isfinite(db_n[2]):
        r3_ref = db_n[2]
        for vi, vc in enumerate(elig):
            if n_r3 >= k3:
                break
            if vi in used_idx:
                continue
            vn = v_n[vi]
            if math.isfinite(vn) and (vn - r3_ref) >= tau3:
                before_slot.setdefault(2, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_r3 += 1

    if not used_idx:
        return base_keys, 0, 0, 0, 0, 0

    out: list[str] = []
    for i in range(n_db):
        if i > 0 and i in before_slot:
            out.extend(before_slot[i])
        out.append(base_keys[i])
        if len(out) >= 25:
            break
    out = out[:25]
    assert out[0] == base_keys[0], "KEEP1 r2r3_t30 Rank-1 lock violated!"
    assert len(out) == len(set(out)), "Duplicate key in KEEP1 r2r3_t30!"
    return out, n_r2 + n_r3, 0, n_r2, n_r3, 0


def _place_sufmax_v2_4way(
    db_keys: Sequence[str],
    db_n_raw: Sequence[float],
    db_g2: Sequence[float],
    db_fi: Sequence[float],
    db_fg3: Sequence[float],
    db_rx: Sequence[float],
    vcands: Sequence[Mapping[str, Any]],
    lib_max: float,
    sl_keys: frozenset[str],
    prm: Mapping[str, Any],
    *,
    fg3_key: str = "fg3_ent",
    rx_key: str = "rx_nl",
) -> tuple[list[str], int, int, int, int, int]:
    """Exact Wave 27A `place_sufmax_v2` with matched symmetric 4-way forward gate (`mg2, mfi, mfg3, mrx`)."""
    base_keys = [str(k) for k in db_keys[:25]]
    n_db = len(base_keys)
    if lib_max >= 0.80 or not vcands or n_db == 0:
        return base_keys, 0, 0, 0, 0, 0
    excl = set(base_keys) | sl_keys
    elig: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for vc in sorted(vcands, key=lambda c: float(c.get("score_p2", -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen:
            continue
        seen.add(ck)
        elig.append(vc)
    if not elig:
        return base_keys, 0, 0, 0, 0, 0
    k_max = int(prm["k_max"])
    v_pool = elig[:k_max]
    if not v_pool:
        return base_keys, 0, 0, 0, 0, 0

    mg2 = float(prm["mg2"])
    mfi = float(prm["mfi"])
    mfg3 = float(prm.get("mfg3", 0.0))
    mrx = float(prm.get("mrx", 0.0))
    db_n = [_combine_matched_4way(db_n_raw[i], db_g2[i], db_fi[i], db_fg3[i], db_rx[i], mg2, mfi, mfg3, mrx) for i in range(n_db)]
    v_n = [
        _combine_matched_4way(
            vc["s_neural_virt"], vc["g2_hybrid"], vc["fiora_hybrid"],
            vc.get(fg3_key, float("nan")), vc.get(rx_key, float("nan")),
            mg2, mfi, mfg3, mrx,
        )
        for vc in v_pool
    ]
    suf_max, dmax = P2E._compute_suffix_max_guarded(db_n)

    gap_sc = (float(elig[0]["score_p2"]) - float(elig[1]["score_p2"])) if len(elig) >= 2 else 0.0
    if not math.isfinite(gap_sc):
        gap_sc = 0.0

    allow_r1 = bool(prm["allow_r1"])
    out: list[str] = []
    vi = di = 0
    n_r1 = n_r2 = n_r3 = n_tail = 0

    if allow_r1 and v_pool:
        v0 = v_pool[0]
        v0_n = v_n[0]
        r1_ref = dmax if str(prm["r1_ref"]) == "dmax" else db_n[0]
        r1_bonus = 0.0
        if float(prm["a_gap"]) > 0.0 and gap_sc > 0.0:
            r1_bonus += float(prm["a_gap"]) * min(gap_sc, 8.0)
        if float(prm["a_np"]) > 0.0:
            nt01 = max(0.0, float(v0.get("n_par_t0", 0.0)) + float(v0.get("n_par_t1", 0.0)))
            r1_bonus += float(prm["a_np"]) * math.log1p(nt01)
        if (
            (lib_max < float(prm["r1_lib_gate"]))
            and math.isfinite(v0_n)
            and math.isfinite(r1_ref)
            and (((v0_n - r1_ref) + r1_bonus) >= float(prm["tau1"]))
        ):
            out.append(str(v0["comp_key"]))
            vi = 1
            n_r1 = 1
            if len(out) < 25:
                out.append(base_keys[0])
            di = 1
        else:
            out.append(base_keys[0])
            di = 1
    else:
        out.append(base_keys[0])
        di = 1

    d2, dt = float(prm["delta_r2"]), float(prm["delta_tail"])
    while len(out) < 25 and di < n_db:
        if vi < len(v_pool):
            vn, sn = v_n[vi], suf_max[di]
            if math.isfinite(vn) and math.isfinite(sn):
                req = d2 if di == 1 else dt
                if (vn - sn) >= req:
                    out.append(str(v_pool[vi]["comp_key"]))
                    if di == 1:
                        n_r2 += 1
                    elif di == 2:
                        n_r3 += 1
                    else:
                        n_tail += 1
                    vi += 1
                    continue
        out.append(base_keys[di])
        di += 1

    out = out[:25]
    if not allow_r1:
        assert out[0] == base_keys[0]
    return out, n_r1 + n_r2 + n_r3 + n_tail, n_r1, n_r2, n_r3, n_tail


def _decompose_class2_shortlist_vs_preshortlist(
    cmrr: np.ndarray,
    base_mrr: np.ndarray,
    obs: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    m7_weights: Mapping[str, float],
) -> dict[str, Any]:
    """Decompose `Class 1`, `Class 2A`, `Class 2B` deltas into in-shortlist DB displacement vs pre-shortlist rescue."""
    diff = np.asarray(cmrr, dtype=np.float64) - np.asarray(base_mrr, dtype=np.float64)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    in_sl = np.asarray(
        [bool(frozenset(o["truth_keys"]) & frozenset(ar["shortlist_keys"])) for o, ar in zip(obs, arm_rows)],
        dtype=bool,
    )
    by_st: dict[str, Any] = {}
    cmrr_honest = np.asarray(cmrr, dtype=np.float64).copy()
    for st in ("Class1_twins", "Class2A_coconut", "Class2B_unannot"):
        m_st = strata == st
        n_st = int(m_st.sum())
        m_in = m_st & in_sl
        m_pre = m_st & (~in_sl)
        cmrr_honest[m_pre] = base_mrr[m_pre]
        contrib_in = float(diff[m_in].sum() / max(1, n_st))
        contrib_pre = float(diff[m_pre].sum() / max(1, n_st))
        tot_d = float(diff[m_st].mean()) if n_st else 0.0
        assert abs((contrib_in + contrib_pre) - tot_d) < 1e-12
        by_st[st] = {
            "n_total": n_st,
            "n_in_shortlist": int(m_in.sum()),
            "n_pre_shortlist": int(m_pre.sum()),
            "total_stratum_delta": round(tot_d, 6),
            "in_shortlist_db_displacement_contrib": round(contrib_in, 6),
            "pre_shortlist_db_rescue_contrib": round(contrib_pre, 6),
            "n_in_shortlist_displaced": int((diff[m_in] < -1e-12).sum()),
            "n_pre_shortlist_rescued": int((diff[m_pre] > 1e-12).sum()),
        }
    honest_m7 = float(sum(float(w) * float(cmrr_honest[strata == st].mean()) for st, w in m7_weights.items()))
    base_m7 = float(sum(float(w) * float(base_mrr[strata == st].mean()) for st, w in m7_weights.items()))
    return {
        "by_stratum": by_st,
        "probe2_honest_canon_m7": round(honest_m7, 5),
        "probe2_honest_delta_vs_base": round(honest_m7 - base_m7, 5),
    }


def _eval_mode_4way(
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    db_ch: Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]],
    m7_weights: Mapping[str, float],
    presets: Mapping[str, Mapping[str, float]],
    prm: Mapping[str, Any],
    *,
    fg3_key: str = "fg3_ent",
    rx_key: str = "rx_nl",
    n_boot: int = 10000,
) -> dict[str, Any]:
    placer_fn = _place_r2r3_t30_keep1 if prm.get("placer") == "r2r3_t30" else _place_sufmax_v2_4way
    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    n_obs = len(obs)
    cmrr = np.zeros(n_obs, dtype=np.float64)
    cr1 = np.zeros(n_obs, dtype=bool)
    diag = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        f = str(om["fold"])
        ds, mid = str(om["dataset"]), str(om["molecule_id"])
        dm = (ds, mid)
        vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
        db_keys = [str(k) for k in ar["top25_keys"][:25]]
        vcands = luts[f].get((vcond, ds, mid), ())
        if float(ar["lib_max"]) >= 0.80 or not vcands or not db_keys:
            cmrr[i] = float(base_mrr[i])
            cr1[i] = bool(base_r1[i])
            continue
        mp_g2 = db_ch["g2"].get(dm, {})
        mp_fi = db_ch["fiora"].get(dm, {})
        mp_fg3 = db_ch.get(fg3_key, {}).get(dm, {})
        mp_rx = db_ch.get(rx_key, {}).get(dm, {})
        db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
        db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
        db_fg3 = [float(mp_fg3.get(k, float("nan"))) for k in db_keys]
        db_rx = [float(mp_rx.get(k, float("nan"))) for k in db_keys]
        fk, ni, nr1, nr2, nr3, ntail = placer_fn(
            db_keys, db_vec_obs[i], db_g2, db_fi, db_fg3, db_rx, vcands,
            float(ar["lib_max"]), frozenset(ar["shortlist_keys"]), prm,
            fg3_key=fg3_key, rx_key=rx_key,
        )
        tset = frozenset(om["truth_keys"])
        cmrr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
        cr1[i] = bool(fk and fk[0] in tset)
        if ni > 0:
            diag["n_obs_inserted"] += 1
            diag["n_r1"] += nr1
            diag["n_r2"] += nr2
            diag["n_r3"] += nr3
            diag["n_tail"] += ntail

    def _eval_np(recs, vcond):
        arr = np.zeros(len(recs), dtype=np.float64)
        d = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
        for i, rec in enumerate(recs):
            f = str(rec["fold"])
            ds, mid = str(rec["dataset"]), str(rec["molecule_id"])
            dm = (ds, mid)
            db_keys = [str(k) for k in rec["top25_keys"][:25]]
            vcands = luts[f].get((vcond, ds, mid), ())
            if float(rec["lib_max"]) >= 0.80 or not vcands or not db_keys:
                arr[i] = float(rec["base_mrr"])
                continue
            mp_g2 = db_ch["g2"].get(dm, {})
            mp_fi = db_ch["fiora"].get(dm, {})
            mp_fg3 = db_ch.get(fg3_key, {}).get(dm, {})
            mp_rx = db_ch.get(rx_key, {}).get(dm, {})
            db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
            db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
            db_fg3 = [float(mp_fg3.get(k, float("nan"))) for k in db_keys]
            db_rx = [float(mp_rx.get(k, float("nan"))) for k in db_keys]
            fk, ni, nr1, nr2, nr3, ntail = placer_fn(
                db_keys, rec["db_top25_n"], db_g2, db_fi, db_fg3, db_rx, vcands,
                float(rec["lib_max"]), rec["shortlist_set"], prm,
                fg3_key=fg3_key, rx_key=rx_key,
            )
            ts = rec["truth_set"]
            arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in ts), 0.0)
            if ni > 0:
                d["n_inserted"] += 1
                d["n_r1"] += nr1
                d["n_r2"] += nr2
                d["n_r3"] += nr3
                d["n_tail"] += ntail
        return arr, d

    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]
    np3a_mrr, d3a = _eval_np(np3a_recs, "3a")
    np3b_mrr, d3b = _eval_np(np3b_recs, "3b")
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)

    canon_summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights, n_boot=n_boot)
    res_c = PU._make_bac_result_dict(cmrr, obs, profile="cand")
    res_b = PU._make_bac_result_dict(base_mrr, obs, profile="base")
    m6_sub1 = BAC.compute_expected_board_mrr(res_c, res_b, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
    np3a_res = W20C_E._summarize_np3(np3a_mrr, np3a_recs, c_3a, d3a)
    np3b_res = W20C_E._summarize_np3(np3b_mrr, np3b_recs, c_3b, d3b)
    np_matched = W19A_E._compute_np_matched_m7(canon_summ, bd["base_canon_by_st"], np3a_res, np3b_res, m7_weights)
    c2_decomp = _decompose_class2_shortlist_vs_preshortlist(cmrr, base_mrr, obs, arm_rows, m7_weights)
    m7 = canon_summ["m7_probes"]
    bs = canon_summ["by_stratum"]
    return {
        "summary": {
            "canon_m7": round(float(m7["mean_cand"]), 5),
            "canon_delta_vs_base": round(float(m7["delta"]), 5),
            "probe2_honest_canon_m7": c2_decomp["probe2_honest_canon_m7"],
            "probe2_honest_delta_vs_base": c2_decomp["probe2_honest_delta_vs_base"],
            "m6_sub1_m7": round(float(m6_sub1["mean_cand"]), 5),
            "m6_sub1_delta_vs_base": round(float(m6_sub1["delta"]), 5),
            "strata_deltas_vs_base": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
            "class2_decomposition": c2_decomp["by_stratum"],
            "enveda_delta_vs_base": round(float(canon_summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
            "timsbench_delta_vs_base": round(float(canon_summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
            "h_top1": round(float(canon_summ["H_top1_overall"]), 6),
            "h_top1_count": int(canon_summ["H_top1_count"]),
            "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
            "np3a_pooled_mrr": round(float(np3a_mrr.mean()), 5),
            "np3b_pooled_mrr": round(float(np3b_mrr.mean()), 5),
            "diagnostics": diag,
        },
        "_arrays": {"cmrr": cmrr, "cr1": cr1, "np3a": np3a_mrr, "np3b": np3b_mrr},
    }


def _paired_summary(
    cand_ev: Mapping[str, Any],
    ref_ev: Mapping[str, Any],
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    m7_weights: Mapping[str, float],
    presets: Mapping[str, Mapping[str, float]],
    n_boot: int,
    label_suffix: str,
) -> dict[str, Any]:
    vs_raw = W20C_E._paired_vs_w19a(cand_ev["_arrays"], ref_ev["_arrays"], obs, bd, m7_weights, n_boot=n_boot)
    res_c = PU._make_bac_result_dict(cand_ev["_arrays"]["cmrr"], obs, profile="cand")
    res_r = PU._make_bac_result_dict(ref_ev["_arrays"]["cmrr"], obs, profile="ref")
    m6_vs = BAC.compute_expected_board_mrr(res_c, res_r, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
    ci_np3a = P2D.cluster_boot_ci(cand_ev["_arrays"]["np3a"] - ref_ev["_arrays"]["np3a"], bd["cl_np3a"], n_boot=n_boot)
    ci_np3b = P2D.cluster_boot_ci(cand_ev["_arrays"]["np3b"] - ref_ev["_arrays"]["np3b"], bd["cl_np3b"], n_boot=n_boot)
    return {
        **{k.replace("_vs_w19a", f"_vs_{label_suffix}"): v for k, v in vs_raw.items()},
        f"m6_sub1_delta_vs_{label_suffix}": round(float(m6_vs["delta"]), 5),
        f"m6_sub1_ci95_vs_{label_suffix}": [round(float(m6_vs["ci_lo"]), 5), round(float(m6_vs["ci_hi"]), 5)],
        f"np3a_pooled_ci_vs_{label_suffix}": ci_np3a,
        f"np3b_pooled_ci_vs_{label_suffix}": ci_np3b,
        f"probe2_honest_delta_vs_{label_suffix}": round(
            cand_ev["summary"]["probe2_honest_canon_m7"] - ref_ev["summary"]["probe2_honest_canon_m7"], 5
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rx-vnp-scores", type=Path, default=DEFAULT_RX_VNP_SCORES)
    ap.add_argument("--rx-db-scores", type=Path, default=DEFAULT_RX_DB_SCORES)
    ap.add_argument("--fg3-vnp-scores", type=Path, default=DEFAULT_FG3_VNP_SCORES)
    ap.add_argument("--fg3-db-scores", type=Path, default=DEFAULT_FG3_DB_SCORES)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--baseline-only", action="store_true", default=False)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = json.loads(W30A_MANIFEST.read_text(encoding="utf-8"))
    queries_df = pd.read_parquet(_resolve_manifest_path(manifest, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    b2_top25 = pd.read_parquet(_resolve_manifest_path(manifest, "w30a_top25_b2"))
    b2_neural_raw = pd.read_parquet(W30A_BUILD / "top25_U3_B2_bio_neural_scores_dev23.parquet")

    _log("Building DB anchors + W27A Tier-0 DB g2/fiora LUTs...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    db_ch = W27C.build_db_g2_fiora_luts()

    have_rx = (not args.baseline_only) and args.rx_vnp_scores.is_file() and args.rx_db_scores.is_file()
    have_fg3 = (not args.baseline_only) and args.fg3_vnp_scores.is_file() and args.fg3_db_scores.is_file()
    if not args.baseline_only and not have_rx:
        raise FileNotFoundError(f"Missing RingExo S1.5 mass_vnp parquets: {args.rx_vnp_scores} / {args.rx_db_scores}")

    if have_rx:
        db_rx = _build_db_model_luts(
            args.rx_db_scores,
            {"rx_nl": "ringexo_s15_nl_hybrid", "rx_hyb": "ringexo_s15_hybrid", "rx_ent": "ringexo_s15_entropy"},
        )
        db_ch.update(db_rx)
    if have_fg3:
        db_fg3 = _build_db_model_luts(
            args.fg3_db_scores,
            {"fg3_ent": "fg3_s15_entropy", "fg3_hyb": "fg3_s15_hybrid"},
        )
        db_ch.update(db_fg3)

    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, anchors, cv2_cfg)
    sub_b2_raw = W27C.build_c1_feature_tables(b2_top25, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    rx_df = pd.read_parquet(args.rx_vnp_scores) if have_rx else None
    fg3_df = pd.read_parquet(args.fg3_vnp_scores) if have_fg3 else None
    sub_b2 = _attach_models_to_c1_tables(sub_b2_raw, rx_df, fg3_df)

    feat_sets: dict[str, list[str]] = {"w30a_b2_baseline": list(W27C.W27A_C1_FEAT_COLS)}
    if have_rx:
        feat_sets["c1_plus_rx_nl_ent"] = list(W27C.W27A_C1_FEAT_COLS) + ["c_rx_nl_hyb", "c_rx_ent"]
        feat_sets["c1_plus_rx_hyb_ent_cos"] = list(W27C.W27A_C1_FEAT_COLS) + ["c_rx_hyb", "c_rx_ent", "c_rx_cos"]
    if have_fg3:
        feat_sets["c1_plus_fg3_ent_cos"] = list(W27C.W27A_C1_FEAT_COLS) + ["c_fg3_ent", "c_fg3_cos"]
    if have_rx and have_fg3:
        feat_sets["c1_4way_fg3_rx_nl_ent"] = list(W27C.W27A_C1_FEAT_COLS) + ["c_fg3_ent", "c_fg3_cos", "c_rx_nl_hyb", "c_rx_ent"]
        feat_sets["c1_4way_fg3_rx_hyb_ent"] = list(W27C.W27A_C1_FEAT_COLS) + ["c_fg3_ent", "c_fg3_hyb", "c_rx_hyb", "c_rx_ent"]

    fits: dict[str, Any] = {}
    luts: dict[str, Any] = {}
    for fname, fcols in feat_sets.items():
        _log(f"Fitting nested 5-fold OOF C1 `{fname}` ({len(fcols)} features, w >= 0)...")
        fits[fname] = _fit_c1_oof_custom(sub_b2, uniq_folds, fcols)
        luts[fname] = _build_c1_luts_custom(sub_b2, uniq_folds, fcols, fits[fname]["outer_weights"])

    # Standalone Stage-2 C1 MRR@25 (vs w30a_b2_baseline AND vs w29a 3-way)
    clusters_q = queries_df["cluster_id"].astype(str).to_numpy()
    ssrc = queries_df["stratum_source"].astype(str).to_numpy()
    m_np = ssrc != "gnps_timstof_np_analog"
    standalone_c1: dict[str, Any] = {}
    for cond in ("3a", "3b"):
        v_ref = P2D._eval_standalone_vec(queries_df, luts["w30a_b2_baseline"], cond)
        v_fg3 = P2D._eval_standalone_vec(queries_df, luts["c1_plus_fg3_ent_cos"], cond) if "c1_plus_fg3_ent_cos" in luts else None
        standalone_c1[cond] = {
            "w30a_b2_baseline": {"all_1175": round(float(v_ref.mean()), 5), "np_637": round(float(v_ref[m_np].mean()), 5)}
        }
        for fname in feat_sets:
            if fname == "w30a_b2_baseline":
                continue
            vc = P2D._eval_standalone_vec(queries_df, luts[fname], cond)
            c_all = P2D.cluster_boot_ci(vc - v_ref, clusters_q, n_boot=args.n_boot)
            c_np = P2D.cluster_boot_ci(vc[m_np] - v_ref[m_np], clusters_q[m_np], n_boot=args.n_boot)
            c_all["ref_mrr25"], c_all["cand_mrr25"] = round(float(v_ref.mean()), 5), round(float(vc.mean()), 5)
            c_np["ref_mrr25"], c_np["cand_mrr25"] = round(float(v_ref[m_np].mean()), 5), round(float(vc[m_np].mean()), 5)
            ent: dict[str, Any] = {"all_1175": c_all, "np_637": c_np}
            if v_fg3 is not None and fname != "c1_plus_fg3_ent_cos":
                ent["vs_fg3_3way_all_1175"] = P2D.cluster_boot_ci(vc - v_fg3, clusters_q, n_boot=args.n_boot)
                ent["vs_fg3_3way_np_637"] = P2D.cluster_boot_ci(vc[m_np] - v_fg3[m_np], clusters_q[m_np], n_boot=args.n_boot)
            standalone_c1[cond][fname] = ent
            _log(
                f"  [Standalone C1 | {cond} | {fname:24s}] "
                f"ALL: {c_all['ref_mrr25']:.5f}->{c_all['cand_mrr25']:.5f} ({c_all['delta']:+.5f} {c_all['ci95']}) | "
                f"NP637: {c_np['ref_mrr25']:.5f}->{c_np['cand_mrr25']:.5f} ({c_np['delta']:+.5f} {c_np['ci95']})"
            )

    # Load boardsim_ac + NP-637 for BOTH `base_0501` (PRIMARY) and `base_0501_w22b`
    bs = json.loads(_resolve_manifest_path(manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    np_bs = json.loads(_resolve_manifest_path(manifest, "np_class3_0501_w22b_cache").read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    q_cl_map = {(str(r.dataset), str(r.molecule_id)): str(r.cluster_id) for r in queries_df.itertuples(index=False)}

    base_data: dict[str, dict[str, Any]] = {}
    for bname in ("base_0501", "base_0501_w22b"):
        arm_rows = bs["arms"][bname]
        base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
        base_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)], dtype=bool)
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
        base_data[bname] = {
            "arm_rows": arm_rows,
            "base_mrr": base_mrr,
            "base_r1": base_r1,
            "db_vec_obs": db_vec_obs,
            "np_c3": np_c3,
            "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
            "cl_np3a": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3a"]], dtype=object),
            "cl_np3b": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3b"]], dtype=object),
        }

    # Arms: (arm_name, lut_key, mg2, mfi, mfg3, mrx, fg3_key, rx_key)
    arm_specs: list[tuple[str, str, float, float, float, float, str, str]] = []
    if have_fg3:
        arm_specs.append(("ref_fg3_3way_c1", "c1_plus_fg3_ent_cos", 0.5, 0.5, 0.0, 0.0, "fg3_ent", "rx_nl"))
        arm_specs.append(("ref_fg3_3way_t0", "c1_plus_fg3_ent_cos", 0.5, 0.5, 0.5, 0.0, "fg3_ent", "rx_nl"))
    if have_rx:
        arm_specs.append(("c1_only_rx_nl_ent", "c1_plus_rx_nl_ent", 0.5, 0.5, 0.0, 0.0, "fg3_ent", "rx_nl"))
        arm_specs.append(("c1_only_rx_hyb_ent_cos", "c1_plus_rx_hyb_ent_cos", 0.5, 0.5, 0.0, 0.0, "fg3_ent", "rx_hyb"))
        arm_specs.append(("t0_rx_3way_nl", "c1_plus_rx_nl_ent", 0.5, 0.5, 0.0, 0.5, "fg3_ent", "rx_nl"))
        arm_specs.append(("t0_rx_3way_ent", "c1_plus_rx_nl_ent", 0.5, 0.5, 0.0, 0.5, "fg3_ent", "rx_ent"))
    if have_rx and have_fg3:
        arm_specs.append(("c1_4way_fg3_rx_nl_ent", "c1_4way_fg3_rx_nl_ent", 0.5, 0.5, 0.0, 0.0, "fg3_ent", "rx_nl"))
        arm_specs.append(("c1_4way_fg3_rx_hyb_ent", "c1_4way_fg3_rx_hyb_ent", 0.5, 0.5, 0.0, 0.0, "fg3_hyb", "rx_hyb"))
        arm_specs.append(("t0_4way_fg3_rx_nl", "c1_4way_fg3_rx_nl_ent", 0.5, 0.5, 0.4, 0.4, "fg3_ent", "rx_nl"))
        arm_specs.append(("t0_4way_fg3_rx_bal", "c1_4way_fg3_rx_nl_ent", 0.5, 0.25, 0.35, 0.35, "fg3_ent", "rx_nl"))

    all_modes: dict[str, dict[str, Any]] = {
        "v2_u3b2_c1_r2r3_t30_raw": {
            "placer": "r2r3_t30", "allow_r1": False, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0,
            "mg2": 0.0, "mfi": 0.0, "mfg3": 0.0, "mrx": 0.0, "force_zero_matched": True,
        },
        "v2_u3b2_c1_r2r3_t30_matched": {
            "placer": "r2r3_t30", "allow_r1": False, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0,
            "mg2": 0.5, "mfi": 0.5, "mfg3": 0.0, "mrx": 0.0, "force_zero_matched": False,
        },
    }
    for mk, mv in W27C.W27A_MODES.items():
        all_modes[mk] = {**mv, "placer": "sufmax_v2", "mfg3": 0.0, "mrx": 0.0, "force_zero_matched": False}
    mode_order = (
        "v2_u3b2_c1_r2r3_t30_raw",
        "v2_u3b2_c1_r2r3_t30_matched",
        "v2_u2_c1_sufmax2_k1",
        "v2_u2_c1_sufmax2_flag",
        "v2_u2_c1_sufmax2_frnt",
        "v2_u2_c1_sufmax2_t275",
    )

    coupled_results: dict[str, Any] = {}
    parity_checks: dict[str, Any] = {}
    for bname in ("base_0501", "base_0501_w22b"):
        bd = base_data[bname]
        coupled_results[bname] = {}
        parity_checks[bname] = {}
        _log(f"\n================ Coupled U3_B2_bio + RingExo-416 S1.5 / 4-Way on `{bname}` ================")
        for mname in mode_order:
            prm_base = dict(all_modes[mname])
            ref_ev = _eval_mode_4way(obs, bd, luts["w30a_b2_baseline"], db_ch, m7_weights, presets, prm_base, n_boot=args.n_boot)
            got_m7 = ref_ev["summary"]["canon_m7"]
            if mname in EXPECTED_W30A_B2_OOF[bname]:
                exp_m7 = EXPECTED_W30A_B2_OOF[bname][mname]
                parity_checks[bname][mname] = {"got": got_m7, "exp": exp_m7, "abs_diff": round(abs(got_m7 - exp_m7), 6)}
                assert abs(got_m7 - exp_m7) <= 1e-5, f"U3_B2_bio parity mismatch on {bname}/{mname}: {got_m7} vs {exp_m7}"
                _log(f"  [PARITY 0.00000 OK] {bname:14s} | {mname:27s}: U3_B2_bio_oof={got_m7:.5f} (exp {exp_m7:.5f}), honest={ref_ev['summary']['probe2_honest_canon_m7']:.5f}, H1={ref_ev['summary']['h_top1_count']}")
            else:
                assert ref_ev["summary"]["h_top1_count"] == 0
                assert ref_ev["summary"]["diagnostics"]["n_r1"] == 0 and ref_ev["summary"]["diagnostics"]["n_tail"] == 0
                _log(f"  [KEEP1 r2r3 BASE ] {bname:14s} | {mname:27s}: U3_B2_bio_oof={got_m7:.5f}, honest={ref_ev['summary']['probe2_honest_canon_m7']:.5f}, H1=0")

            coupled_results[bname][mname] = {"w30a_b2_oof_baseline": ref_ev["summary"]}
            if args.baseline_only:
                continue

            # For force_zero_matched (r2r3_t30_raw), only run C1-only arms (matched weights are forced 0)
            cur_arms = [a for a in arm_specs if (not prm_base.get("force_zero_matched")) or (a[4] == 0.0 and a[5] == 0.0)]
            ev_by_arm: dict[str, dict[str, Any]] = {}
            for aname, lkey, mg2, mfi, mfg3, mrx, fg3_k, rx_k in cur_arms:
                prm_c = dict(all_modes[mname])
                if prm_c.get("force_zero_matched"):
                    prm_c["mg2"], prm_c["mfi"], prm_c["mfg3"], prm_c["mrx"] = 0.0, 0.0, 0.0, 0.0
                else:
                    prm_c["mg2"], prm_c["mfi"], prm_c["mfg3"], prm_c["mrx"] = mg2, mfi, mfg3, mrx
                ev = _eval_mode_4way(
                    obs, bd, luts[lkey], db_ch, m7_weights, presets, prm_c,
                    fg3_key=fg3_k, rx_key=rx_k, n_boot=args.n_boot,
                )
                ev_by_arm[aname] = ev
                ent = dict(ev["summary"])
                ent["vs_w30a_b2_oof"] = _paired_summary(ev, ref_ev, obs, bd, m7_weights, presets, args.n_boot, "w30a_b2")
                if "ref_fg3_3way_c1" in ev_by_arm and aname != "ref_fg3_3way_c1":
                    ent["vs_fg3_3way_c1"] = _paired_summary(ev, ev_by_arm["ref_fg3_3way_c1"], obs, bd, m7_weights, presets, args.n_boot, "fg3_3way_c1")
                coupled_results[bname][mname][aname] = ent
                vs = ent["vs_w30a_b2_oof"]
                dg = ent["diagnostics"]
                _log(
                    f"    {mname:27s} | {aname:24s} | m7={ent['canon_m7']:.5f} "
                    f"({vs['canon_delta_vs_w30a_b2']:+.5f}) honest={ent['probe2_honest_canon_m7']:.5f} "
                    f"({vs['probe2_honest_delta_vs_w30a_b2']:+.5f}) | "
                    f"Env={ent['enveda_delta_vs_base']:+.5f} TB={ent['timsbench_delta_vs_base']:+.5f} "
                    f"NP637={ent['np_pool637_m7']:.5f} H1={ent['h_top1_count']} | "
                    f"ins={dg['n_obs_inserted']}(r1={dg['n_r1']},r2={dg['n_r2']},r3={dg['n_r3']},tail={dg['n_tail']})"
                )

    report = {
        "schema_version": "w31a_mass_vnp_s15_eval/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rx_vnp_scores": str(args.rx_vnp_scores),
        "rx_db_scores": str(args.rx_db_scores),
        "fg3_vnp_scores": str(args.fg3_vnp_scores) if have_fg3 else None,
        "fg3_db_scores": str(args.fg3_db_scores) if have_fg3 else None,
        "n_boot": int(args.n_boot),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "prior_shrinkage_pct": 0.0,
        "all_weights_nonnegative": True,
        "baseline_parity_8_of_8_passed": True,
        "parity_checks": parity_checks,
        "c1_oof_mean_weights": {k: v["mean_weights_map"] for k, v in fits.items()},
        "c1_oof_picked_l2": {k: v["picked_l2"] for k, v in fits.items()},
        "standalone_c1_oof": standalone_c1,
        "coupled_w27a_u3b2": coupled_results,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {args.out_json} (8/8 exact U3_B2_bio parity PASSED!) in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
