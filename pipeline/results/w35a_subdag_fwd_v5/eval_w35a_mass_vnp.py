#!/usr/bin/env python3
"""Wave 35A (`SubDAG-512` Ep 16) — 0-CU `mass_vnp U3_B2_bio` Standalone & Coupled `boardsim_ac dev_2_3` Eval.

Evaluates:
  - Adding `SubDAG-512` (`hybrid`, `entropy`, `cosine`) directly into `w30a U3_B2_bio` Class-3 `C1_centered`
    (nested 5-fold OOF, `w >= 0`, `0%` prior shrinkage),
  - Stacking with `FIORA-G3 S1.5` (4-way), AND
  - Full **5-way forward physics ensemble (`GLACIER v2 + FIORA v2 + FIORA-G3 S1.5 + RingExo-416 S1.5 + SubDAG-512`)**
    inside `C1_centered` and symmetric Tier-0 forward placement gates (`KEEP1 r2r3_t30_raw`, `r2r3_t30_matched`,
    `sufmax2_k1`, `flag`, `frnt`) on BOTH `base_0501` (PRIMARY) and `base_0501_w22b`.

Verifies exact 8/8 `w30a U3_B2_bio` baseline parity first, and reports `canon_m7`, `probe2_honest_canon_m7`,
`Class 2A`/`2B` in-shortlist vs pre-shortlist decomposition, `m6_sub1`, `H_top1`, `Enveda`, `TIMS Bench`,
`NP-637` (`3A`/`3B`), and paired `n_boot = 10,000` cluster-bootstrap CIs vs `w30a_b2_baseline`, `3-way (FG3)`,
and `4-way (FG3 + RingExo)`. Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads.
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

DEFAULT_SD_VNP = OUT / "w35a_subdag_fwd_v5" / "colab_out" / "full" / "mass_vnp_subdag_scores.parquet"
DEFAULT_SD_DB = OUT / "w35a_subdag_fwd_v5" / "colab_out" / "full" / "dev04_scores_full.parquet"
DEFAULT_FG3_VNP = Path("/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/mass_vnp/top25_U3_B2_bio_fg3_s15_dev23.parquet")
DEFAULT_FG3_DB = Path("/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/mass_vnp/dev23_db_shortlist_fg3_s15.parquet")
DEFAULT_RX_VNP = Path("/home/dean/mass-spec-w31a-ringexo-fwd-v4/build/w31a_ringexo_fwd_v4/colab_out_s15/mass_vnp/top25_U3_B2_bio_ringexo_s15_dev23.parquet")
DEFAULT_RX_DB = Path("/home/dean/mass-spec-w31a-ringexo-fwd-v4/build/w31a_ringexo_fwd_v4/colab_out_s15/mass_vnp/dev23_db_shortlist_ringexo_s15.parquet")
DEFAULT_OUT = Path(__file__).resolve().parent / "eval_w35a_mass_vnp_report.json"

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


def _build_db_model_luts(db_scores_pq: Path, col_map: Mapping[str, str]) -> dict[str, dict[tuple[str, str], dict[str, float]]]:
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
    sd_df: pd.DataFrame,
    fg3_df: pd.DataFrame | None,
    rx_df: pd.DataFrame | None,
) -> dict[str, pd.DataFrame]:
    sd_m = sd_df[["dataset", "molecule_id", "smiles", "subdag_hybrid", "subdag_entropy", "subdag_cosine"]].drop_duplicates(["dataset", "molecule_id", "smiles"], keep="first")
    fg3_m = fg3_df[["dataset", "molecule_id", "smiles", "fg3_s15_hybrid", "fg3_s15_entropy", "fg3_s15_cosine"]].drop_duplicates(["dataset", "molecule_id", "smiles"], keep="first") if fg3_df is not None else None
    rx_m = rx_df[["dataset", "molecule_id", "smiles", "ringexo_s15_hybrid", "ringexo_s15_nl_hybrid", "ringexo_s15_entropy", "ringexo_s15_cosine"]].drop_duplicates(["dataset", "molecule_id", "smiles"], keep="first") if rx_df is not None else None

    out: dict[str, pd.DataFrame] = {}
    for cond, sub in sub_by_cond.items():
        m = sub.copy()
        q_int = m["query_idx"].to_numpy(dtype=np.int64)
        m = m.merge(sd_m, on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
        assert int(m["subdag_hybrid"].isna().sum()) == 0, f"Missing SubDAG scores on cond={cond}!"
        m["c_sd_hyb"] = W27C._centered_within_mol(m["subdag_hybrid"].to_numpy(dtype=np.float64), q_int, 0.10)
        m["c_sd_ent"] = W27C._centered_within_mol(m["subdag_entropy"].to_numpy(dtype=np.float64), q_int, 0.10)
        m["c_sd_cos"] = W27C._centered_within_mol(m["subdag_cosine"].to_numpy(dtype=np.float64), q_int, 0.10)

        if fg3_m is not None:
            m = m.merge(fg3_m, on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
            assert int(m["fg3_s15_hybrid"].isna().sum()) == 0, f"Missing fg3 scores on cond={cond}!"
            m["c_fg3_ent"] = W27C._centered_within_mol(m["fg3_s15_entropy"].to_numpy(dtype=np.float64), q_int, 0.10)
            m["c_fg3_hyb"] = W27C._centered_within_mol(m["fg3_s15_hybrid"].to_numpy(dtype=np.float64), q_int, 0.10)
            m["c_fg3_cos"] = W27C._centered_within_mol(m["fg3_s15_cosine"].to_numpy(dtype=np.float64), q_int, 0.10)
        else:
            for c in ("fg3_s15_hybrid", "fg3_s15_entropy", "fg3_s15_cosine"):
                m[c] = np.nan

        if rx_m is not None:
            m = m.merge(rx_m, on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
            assert int(m["ringexo_s15_hybrid"].isna().sum()) == 0, f"Missing rx scores on cond={cond}!"
            m["c_rx_nl_hyb"] = W27C._centered_within_mol(m["ringexo_s15_nl_hybrid"].to_numpy(dtype=np.float64), q_int, 0.10)
            m["c_rx_hyb"] = W27C._centered_within_mol(m["ringexo_s15_hybrid"].to_numpy(dtype=np.float64), q_int, 0.10)
            m["c_rx_ent"] = W27C._centered_within_mol(m["ringexo_s15_entropy"].to_numpy(dtype=np.float64), q_int, 0.10)
        else:
            for c in ("ringexo_s15_hybrid", "ringexo_s15_nl_hybrid", "ringexo_s15_entropy"):
                m[c] = np.nan
        out[cond] = m
    return out


def _fit_c1_oof_custom(sub_by_cond: Mapping[str, pd.DataFrame], uniq_folds: Sequence[str], feat_cols: Sequence[str], l2_grid: Sequence[float] = (1e-2, 5e-2, 2e-1, 5e-1)) -> dict[str, Any]:
    sub = sub_by_cond["base"]
    X = np.nan_to_num(sub[list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
    q_ids = sub["query_idx"].to_numpy(dtype=np.int64)
    folds = sub["fold"].astype(str).to_numpy()
    is_ans = sub["is_answer"].to_numpy(dtype=bool)
    order = np.argsort(q_ids, kind="mergesort")
    qs = q_ids[order]
    seg = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
    ends = np.r_[seg[1:], len(order)]
    q_grps = []
    for a, b in zip(seg.tolist(), ends.tolist()):
        rr = order[a:b]
        al = np.flatnonzero(is_ans[rr])
        if 0 < len(al) < len(rr):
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
        assert bool(np.all(w_out >= 0.0)), f"Negative weight: {w_out}"
        outer_weights[f_out] = w_out
    mean_w = np.mean([outer_weights[f] for f in uniq_folds], axis=0)
    return {
        "feat_cols": list(feat_cols),
        "outer_weights": outer_weights,
        "mean_weights": mean_w,
        "mean_weights_map": {c: round(float(v), 5) for c, v in zip(feat_cols, mean_w.tolist())},
        "picked_l2": picked_l2,
    }


def _build_c1_luts_custom(sub_by_cond: Mapping[str, pd.DataFrame], uniq_folds: Sequence[str], feat_cols: Sequence[str], weights_by_fold: Mapping[str, np.ndarray]) -> dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]]:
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
            "rx_nl": sub["ringexo_s15_nl_hybrid"].to_numpy(dtype=np.float64),
            "sd_hyb": sub["subdag_hybrid"].to_numpy(dtype=np.float64),
            "sd_ent": sub["subdag_entropy"].to_numpy(dtype=np.float64),
            "nt0": sub["n_par_t0"].to_numpy(dtype=np.float64),
            "nt1": sub["n_par_t1"].to_numpy(dtype=np.float64),
            "a1": sub["any_1step_f"].to_numpy(dtype=np.float64) > 0.5,
        }).sort_values(["fold", "ds", "mid", "sc"], ascending=[True, True, True, False], kind="mergesort")
        for (f_out, dk, mk), grp in df_c.groupby(["fold", "ds", "mid"], sort=False):
            luts[str(f_out)][(cond, str(dk), str(mk))] = [
                {
                    "comp_key": str(r.ck), "score_p2": float(r.sc), "score_p2_oof": float(r.sc),
                    "s_neural_virt": float(r.sn), "g2_hybrid": float(r.g2), "fiora_hybrid": float(r.fi),
                    "fg3_ent": float(r.fg3_ent), "rx_nl": float(r.rx_nl),
                    "sd_hyb": float(r.sd_hyb), "sd_ent": float(r.sd_ent),
                    "n_par_t0": float(r.nt0), "n_par_t1": float(r.nt1), "any_1step": bool(r.a1),
                }
                for r in grp.itertuples(index=False)
            ]
    return luts


def _combine_matched_5way(base_val: float, g2: float, fi: float, fg3: float, rx: float, sd: float, mg2: float, mfi: float, mfg3: float, mrx: float, msd: float) -> float:
    v = float(base_val)
    if not math.isfinite(v):
        return float("nan")
    for mv, w in ((g2, mg2), (fi, mfi), (fg3, mfg3), (rx, mrx), (sd, msd)):
        if w != 0.0 and math.isfinite(float(mv)):
            v += w * (float(mv) / 0.10)
    return v


def _place_r2r3_t30_keep1(db_keys, db_n_raw, db_g2, db_fi, db_fg3, db_rx, db_sd, vcands, lib_max, sl_keys, prm, sd_key="sd_ent"):
    base_keys = [str(k) for k in db_keys[:25]]
    n_db = len(base_keys)
    if lib_max >= 0.80 or not vcands or n_db == 0:
        return base_keys, 0, 0, 0, 0, 0
    excl = set(base_keys) | sl_keys
    elig, seen = [], set()
    for vc in sorted(vcands, key=lambda c: float(c.get("score_p2", -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen:
            continue
        seen.add(ck)
        elig.append(vc)
    if not elig:
        return base_keys, 0, 0, 0, 0, 0
    mg2, mfi, mfg3, mrx, msd = float(prm.get("mg2", 0.0)), float(prm.get("mfi", 0.0)), float(prm.get("mfg3", 0.0)), float(prm.get("mrx", 0.0)), float(prm.get("msd", 0.0))
    db_n = [_combine_matched_5way(db_n_raw[i], db_g2[i], db_fi[i], db_fg3[i], db_rx[i], db_sd[i], mg2, mfi, mfg3, mrx, msd) for i in range(n_db)]
    v_n = [_combine_matched_5way(vc["s_neural_virt"], vc["g2_hybrid"], vc["fiora_hybrid"], vc.get("fg3_ent", float("nan")), vc.get("rx_nl", float("nan")), vc.get(sd_key, float("nan")), mg2, mfi, mfg3, mrx, msd) for vc in elig]

    k2, tau2, k3, tau3 = int(prm.get("k2", 2)), float(prm.get("tau2", 3.0)), int(prm.get("k3", 1)), float(prm.get("tau3", 3.0))
    before_slot: dict[int, list[str]] = {}
    used_idx: set[int] = set()
    n_r2 = n_r3 = 0
    if k2 > 0 and n_db >= 2 and math.isfinite(db_n[1]):
        r2_ref = db_n[1]
        for vi, vc in enumerate(elig):
            if n_r2 >= k2:
                break
            if math.isfinite(v_n[vi]) and (v_n[vi] - r2_ref) >= tau2:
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
            if math.isfinite(v_n[vi]) and (v_n[vi] - r3_ref) >= tau3:
                before_slot.setdefault(2, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_r3 += 1
    if not used_idx:
        return base_keys, 0, 0, 0, 0, 0
    out = []
    for i in range(n_db):
        if i > 0 and i in before_slot:
            out.extend(before_slot[i])
        out.append(base_keys[i])
        if len(out) >= 25:
            break
    out = out[:25]
    assert out[0] == base_keys[0]
    return out, n_r2 + n_r3, 0, n_r2, n_r3, 0


def _place_sufmax_v2_5way(db_keys, db_n_raw, db_g2, db_fi, db_fg3, db_rx, db_sd, vcands, lib_max, sl_keys, prm, sd_key="sd_ent"):
    base_keys = [str(k) for k in db_keys[:25]]
    n_db = len(base_keys)
    if lib_max >= 0.80 or not vcands or n_db == 0:
        return base_keys, 0, 0, 0, 0, 0
    excl = set(base_keys) | sl_keys
    elig, seen = [], set()
    for vc in sorted(vcands, key=lambda c: float(c.get("score_p2", -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen:
            continue
        seen.add(ck)
        elig.append(vc)
    if not elig:
        return base_keys, 0, 0, 0, 0, 0
    v_pool = elig[: int(prm["k_max"])]
    if not v_pool:
        return base_keys, 0, 0, 0, 0, 0
    mg2, mfi, mfg3, mrx, msd = float(prm["mg2"]), float(prm["mfi"]), float(prm.get("mfg3", 0.0)), float(prm.get("mrx", 0.0)), float(prm.get("msd", 0.0))
    db_n = [_combine_matched_5way(db_n_raw[i], db_g2[i], db_fi[i], db_fg3[i], db_rx[i], db_sd[i], mg2, mfi, mfg3, mrx, msd) for i in range(n_db)]
    v_n = [_combine_matched_5way(vc["s_neural_virt"], vc["g2_hybrid"], vc["fiora_hybrid"], vc.get("fg3_ent", float("nan")), vc.get("rx_nl", float("nan")), vc.get(sd_key, float("nan")), mg2, mfi, mfg3, mrx, msd) for vc in v_pool]
    suf_max, dmax = P2E._compute_suffix_max_guarded(db_n)
    gap_sc = (float(elig[0]["score_p2"]) - float(elig[1]["score_p2"])) if len(elig) >= 2 else 0.0
    if not math.isfinite(gap_sc):
        gap_sc = 0.0
    allow_r1 = bool(prm["allow_r1"])
    out, vi, di = [], 0, 0
    n_r1 = n_r2 = n_r3 = n_tail = 0
    if allow_r1 and v_pool:
        v0, v0_n = v_pool[0], v_n[0]
        r1_ref = dmax if str(prm["r1_ref"]) == "dmax" else db_n[0]
        r1_bonus = 0.0
        if float(prm["a_gap"]) > 0.0 and gap_sc > 0.0:
            r1_bonus += float(prm["a_gap"]) * min(gap_sc, 8.0)
        if float(prm["a_np"]) > 0.0:
            r1_bonus += float(prm["a_np"]) * math.log1p(max(0.0, float(v0.get("n_par_t0", 0.0)) + float(v0.get("n_par_t1", 0.0))))
        if (lib_max < float(prm["r1_lib_gate"])) and math.isfinite(v0_n) and math.isfinite(r1_ref) and (((v0_n - r1_ref) + r1_bonus) >= float(prm["tau1"])):
            out.append(str(v0["comp_key"]))
            vi, n_r1 = 1, 1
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
            if math.isfinite(vn) and math.isfinite(sn) and (vn - sn) >= (d2 if di == 1 else dt):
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


def _decompose_class2(cmrr, base_mrr, obs, arm_rows, m7_weights):
    diff = np.asarray(cmrr, dtype=np.float64) - np.asarray(base_mrr, dtype=np.float64)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    in_sl = np.asarray([bool(frozenset(o["truth_keys"]) & frozenset(ar["shortlist_keys"])) for o, ar in zip(obs, arm_rows)], dtype=bool)
    by_st = {}
    cmrr_honest = np.asarray(cmrr, dtype=np.float64).copy()
    for st in ("Class1_twins", "Class2A_coconut", "Class2B_unannot"):
        m_st = strata == st
        n_st = int(m_st.sum())
        m_in, m_pre = m_st & in_sl, m_st & (~in_sl)
        cmrr_honest[m_pre] = base_mrr[m_pre]
        by_st[st] = {
            "n_total": n_st,
            "n_in_shortlist": int(m_in.sum()),
            "n_pre_shortlist": int(m_pre.sum()),
            "total_stratum_delta": round(float(diff[m_st].mean()) if n_st else 0.0, 6),
            "in_shortlist_db_displacement_contrib": round(float(diff[m_in].sum() / max(1, n_st)), 6),
            "pre_shortlist_db_rescue_contrib": round(float(diff[m_pre].sum() / max(1, n_st)), 6),
        }
    honest_m7 = float(sum(float(w) * float(cmrr_honest[strata == st].mean()) for st, w in m7_weights.items()))
    base_m7 = float(sum(float(w) * float(base_mrr[strata == st].mean()) for st, w in m7_weights.items()))
    return {
        "by_stratum": by_st,
        "probe2_honest_canon_m7": round(honest_m7, 5),
        "probe2_honest_delta_vs_base": round(honest_m7 - base_m7, 5),
    }


def _eval_mode_5way(obs, bd, luts, db_ch, m7_weights, presets, prm, sd_key="sd_ent", n_boot=10000):
    placer_fn = _place_r2r3_t30_keep1 if prm.get("placer") == "r2r3_t30" else _place_sufmax_v2_5way
    arm_rows, db_vec_obs, base_mrr, base_r1 = bd["arm_rows"], bd["db_vec_obs"], bd["base_mrr"], bd["base_r1"]
    n_obs = len(obs)
    cmrr = np.zeros(n_obs, dtype=np.float64)
    cr1 = np.zeros(n_obs, dtype=bool)
    diag = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        f, ds, mid = str(om["fold"]), str(om["dataset"]), str(om["molecule_id"])
        dm = (ds, mid)
        vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
        db_keys = [str(k) for k in ar["top25_keys"][:25]]
        vcands = luts[f].get((vcond, ds, mid), ())
        if float(ar["lib_max"]) >= 0.80 or not vcands or not db_keys:
            cmrr[i], cr1[i] = float(base_mrr[i]), bool(base_r1[i])
            continue
        db_g2 = [float(db_ch["g2"].get(dm, {}).get(k, float("nan"))) for k in db_keys]
        db_fi = [float(db_ch["fiora"].get(dm, {}).get(k, float("nan"))) for k in db_keys]
        db_fg3 = [float(db_ch.get("fg3_ent", {}).get(dm, {}).get(k, float("nan"))) for k in db_keys]
        db_rx = [float(db_ch.get("rx_nl", {}).get(dm, {}).get(k, float("nan"))) for k in db_keys]
        db_sd = [float(db_ch.get(sd_key, {}).get(dm, {}).get(k, float("nan"))) for k in db_keys]
        fk, ni, nr1, nr2, nr3, ntail = placer_fn(db_keys, db_vec_obs[i], db_g2, db_fi, db_fg3, db_rx, db_sd, vcands, float(ar["lib_max"]), frozenset(ar["shortlist_keys"]), prm, sd_key=sd_key)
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
            f, ds, mid = str(rec["fold"]), str(rec["dataset"]), str(rec["molecule_id"])
            dm = (ds, mid)
            db_keys = [str(k) for k in rec["top25_keys"][:25]]
            vcands = luts[f].get((vcond, ds, mid), ())
            if float(rec["lib_max"]) >= 0.80 or not vcands or not db_keys:
                arr[i] = float(rec["base_mrr"])
                continue
            db_g2 = [float(db_ch["g2"].get(dm, {}).get(k, float("nan"))) for k in db_keys]
            db_fi = [float(db_ch["fiora"].get(dm, {}).get(k, float("nan"))) for k in db_keys]
            db_fg3 = [float(db_ch.get("fg3_ent", {}).get(dm, {}).get(k, float("nan"))) for k in db_keys]
            db_rx = [float(db_ch.get("rx_nl", {}).get(dm, {}).get(k, float("nan"))) for k in db_keys]
            db_sd = [float(db_ch.get(sd_key, {}).get(dm, {}).get(k, float("nan"))) for k in db_keys]
            fk, ni, nr1, nr2, nr3, ntail = placer_fn(db_keys, rec["db_top25_n"], db_g2, db_fi, db_fg3, db_rx, db_sd, vcands, float(rec["lib_max"]), rec["shortlist_set"], prm, sd_key=sd_key)
            arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in rec["truth_set"]), 0.0)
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
    c2_decomp = _decompose_class2(cmrr, base_mrr, obs, arm_rows, m7_weights)
    m7 = canon_summ["m7_probes"]
    bs = canon_summ["by_stratum"]
    return {
        "summary": {
            "canon_m7": round(float(m7["mean_cand"]), 5),
            "canon_delta_vs_base": round(float(m7["delta"]), 5),
            "probe2_honest_canon_m7": c2_decomp["probe2_honest_canon_m7"],
            "probe2_honest_delta_vs_base": c2_decomp["probe2_honest_delta_vs_base"],
            "m6_sub1_m7": round(float(m6_sub1["mean_cand"]), 5),
            "strata_deltas_vs_base": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
            "enveda_delta_vs_base": round(float(canon_summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
            "timsbench_delta_vs_base": round(float(canon_summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
            "h_top1_count": int(canon_summ["H_top1_count"]),
            "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
            "np3a_pooled_mrr": round(float(np3a_mrr.mean()), 5),
            "np3b_pooled_mrr": round(float(np3b_mrr.mean()), 5),
            "diagnostics": diag,
        },
        "_arrays": {"cmrr": cmrr, "cr1": cr1, "np3a": np3a_mrr, "np3b": np3b_mrr},
    }


def _paired_summary(cand_ev, ref_ev, obs, bd, m7_weights, presets, n_boot, label_suffix):
    vs_raw = W20C_E._paired_vs_w19a(cand_ev["_arrays"], ref_ev["_arrays"], obs, bd, m7_weights, n_boot=n_boot)
    ci_np3a = P2D.cluster_boot_ci(cand_ev["_arrays"]["np3a"] - ref_ev["_arrays"]["np3a"], bd["cl_np3a"], n_boot=n_boot)
    ci_np3b = P2D.cluster_boot_ci(cand_ev["_arrays"]["np3b"] - ref_ev["_arrays"]["np3b"], bd["cl_np3b"], n_boot=n_boot)
    return {
        **{k.replace("_vs_w19a", f"_vs_{label_suffix}"): v for k, v in vs_raw.items()},
        f"np3a_pooled_ci_vs_{label_suffix}": ci_np3a,
        f"np3b_pooled_ci_vs_{label_suffix}": ci_np3b,
        f"probe2_honest_delta_vs_{label_suffix}": round(cand_ev["summary"]["probe2_honest_canon_m7"] - ref_ev["summary"]["probe2_honest_canon_m7"], 5),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sd-vnp", type=Path, default=DEFAULT_SD_VNP)
    ap.add_argument("--sd-db", type=Path, default=DEFAULT_SD_DB)
    ap.add_argument("--fg3-vnp", type=Path, default=DEFAULT_FG3_VNP)
    ap.add_argument("--fg3-db", type=Path, default=DEFAULT_FG3_DB)
    ap.add_argument("--rx-vnp", type=Path, default=DEFAULT_RX_VNP)
    ap.add_argument("--rx-db", type=Path, default=DEFAULT_RX_DB)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = json.loads(W30A_MANIFEST.read_text(encoding="utf-8"))
    queries_df = pd.read_parquet(_resolve_manifest_path(manifest, "queries_dev23")).sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    b2_top25 = pd.read_parquet(_resolve_manifest_path(manifest, "w30a_top25_b2"))
    b2_neural_raw = pd.read_parquet(W30A_BUILD / "top25_U3_B2_bio_neural_scores_dev23.parquet")

    _log("Building DB anchors + 5-way Tier-0 DB forward LUTs (GLACIER v2, FIORA v2, FG3 S1.5, RingExo S1.5, SubDAG-512)...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    db_ch = W27C.build_db_g2_fiora_luts()
    db_ch.update(_build_db_model_luts(args.sd_db, {"sd_hyb": "subdag_u16_hybrid", "sd_ent": "subdag_u16_entropy"}))

    have_fg3 = args.fg3_vnp.is_file() and args.fg3_db.is_file()
    have_rx = args.rx_vnp.is_file() and args.rx_db.is_file()
    if have_fg3:
        db_ch.update(_build_db_model_luts(args.fg3_db, {"fg3_ent": "fg3_s15_entropy", "fg3_hyb": "fg3_s15_hybrid"}))
    if have_rx:
        db_ch.update(_build_db_model_luts(args.rx_db, {"rx_nl": "ringexo_s15_nl_hybrid"}))

    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, anchors, cv2_cfg)
    sub_b2_raw = W27C.build_c1_feature_tables(b2_top25, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    sub_b2 = _attach_models_to_c1_tables(
        sub_b2_raw,
        pd.read_parquet(args.sd_vnp),
        pd.read_parquet(args.fg3_vnp) if have_fg3 else None,
        pd.read_parquet(args.rx_vnp) if have_rx else None,
    )

    feat_sets: dict[str, list[str]] = {
        "w30a_b2_baseline": list(W27C.W27A_C1_FEAT_COLS),
        "c1_plus_subdag_ent_hyb": list(W27C.W27A_C1_FEAT_COLS) + ["c_sd_ent", "c_sd_hyb"],
        "c1_plus_subdag_all3": list(W27C.W27A_C1_FEAT_COLS) + ["c_sd_ent", "c_sd_hyb", "c_sd_cos"],
    }
    if have_fg3:
        feat_sets["ref_fg3_3way"] = list(W27C.W27A_C1_FEAT_COLS) + ["c_fg3_ent", "c_fg3_cos"]
        feat_sets["c1_4way_fg3_subdag"] = list(W27C.W27A_C1_FEAT_COLS) + ["c_fg3_ent", "c_fg3_cos", "c_sd_ent", "c_sd_hyb"]
    if have_fg3 and have_rx:
        feat_sets["ref_4way_fg3_rx"] = list(W27C.W27A_C1_FEAT_COLS) + ["c_fg3_ent", "c_fg3_cos", "c_rx_nl_hyb", "c_rx_ent"]
        feat_sets["c1_5way_fg3_rx_subdag"] = list(W27C.W27A_C1_FEAT_COLS) + ["c_fg3_ent", "c_fg3_cos", "c_rx_nl_hyb", "c_rx_ent", "c_sd_ent", "c_sd_hyb"]

    fits, luts = {}, {}
    for fname, fcols in feat_sets.items():
        _log(f"Fitting nested 5-fold OOF C1 `{fname}` ({len(fcols)} feats, w >= 0)...")
        fits[fname] = _fit_c1_oof_custom(sub_b2, uniq_folds, fcols)
        luts[fname] = _build_c1_luts_custom(sub_b2, uniq_folds, fcols, fits[fname]["outer_weights"])

    clusters_q = queries_df["cluster_id"].astype(str).to_numpy()
    ssrc = queries_df["stratum_source"].astype(str).to_numpy()
    m_np = ssrc != "gnps_timstof_np_analog"
    standalone_c1: dict[str, Any] = {}
    for cond in ("3a", "3b"):
        v_ref = P2D._eval_standalone_vec(queries_df, luts["w30a_b2_baseline"], cond)
        v_fg3 = P2D._eval_standalone_vec(queries_df, luts["ref_fg3_3way"], cond) if "ref_fg3_3way" in luts else None
        v_4w = P2D._eval_standalone_vec(queries_df, luts["ref_4way_fg3_rx"], cond) if "ref_4way_fg3_rx" in luts else None
        standalone_c1[cond] = {"w30a_b2_baseline": {"all_1175": round(float(v_ref.mean()), 5), "np_637": round(float(v_ref[m_np].mean()), 5)}}
        for fname in feat_sets:
            if fname == "w30a_b2_baseline":
                continue
            vc = P2D._eval_standalone_vec(queries_df, luts[fname], cond)
            c_all = P2D.cluster_boot_ci(vc - v_ref, clusters_q, n_boot=args.n_boot)
            c_np = P2D.cluster_boot_ci(vc[m_np] - v_ref[m_np], clusters_q[m_np], n_boot=args.n_boot)
            c_all["ref_mrr25"], c_all["cand_mrr25"] = round(float(v_ref.mean()), 5), round(float(vc.mean()), 5)
            c_np["ref_mrr25"], c_np["cand_mrr25"] = round(float(v_ref[m_np].mean()), 5), round(float(vc[m_np].mean()), 5)
            ent: dict[str, Any] = {"all_1175": c_all, "np_637": c_np}
            if v_fg3 is not None and fname != "ref_fg3_3way":
                ent["vs_3way_np_637"] = P2D.cluster_boot_ci(vc[m_np] - v_fg3[m_np], clusters_q[m_np], n_boot=args.n_boot)
            if v_4w is not None and fname != "ref_4way_fg3_rx":
                ent["vs_4way_all_1175"] = P2D.cluster_boot_ci(vc - v_4w, clusters_q, n_boot=args.n_boot)
                ent["vs_4way_np_637"] = P2D.cluster_boot_ci(vc[m_np] - v_4w[m_np], clusters_q[m_np], n_boot=args.n_boot)
            standalone_c1[cond][fname] = ent
            _log(
                f"  [Standalone C1 | {cond} | {fname:24s}] "
                f"ALL: {c_all['ref_mrr25']:.5f}->{c_all['cand_mrr25']:.5f}({c_all['delta']:+.5f} {c_all['ci95']}) | "
                f"NP637: {c_np['ref_mrr25']:.5f}->{c_np['cand_mrr25']:.5f}({c_np['delta']:+.5f} {c_np['ci95']})"
            )

    bs = json.loads(_resolve_manifest_path(manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    np_bs = json.loads(_resolve_manifest_path(manifest, "np_class3_0501_w22b_cache").read_text(encoding="utf-8"))
    obs, m7_weights = bs["obs"], bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    q_cl_map = {(str(r.dataset), str(r.molecule_id)): str(r.cluster_id) for r in queries_df.itertuples(index=False)}

    base_data = {}
    for bname in ("base_0501", "base_0501_w22b"):
        arm_rows = bs["arms"][bname]
        base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
        base_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)], dtype=bool)
        db_vec_obs = [[float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]] for o, r in zip(obs, arm_rows)]
        np_c3 = W19A_E.build_real_np_class3_records(np_bs, bname, key_to_cv2, db_max_cv2)
        for st_key in ("np_3a", "np_3b"):
            for rec in np_c3[st_key]:
                k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
                rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
                rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
                rec["truth_set"] = frozenset(rec["truth_keys"])
        base_data[bname] = {
            "arm_rows": arm_rows, "base_mrr": base_mrr, "base_r1": base_r1, "db_vec_obs": db_vec_obs, "np_c3": np_c3,
            "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
            "cl_np3a": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3a"]], dtype=object),
            "cl_np3b": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3b"]], dtype=object),
        }

    # Arms: (name, lut_key, mg2, mfi, mfg3, mrx, msd, sd_key)
    arm_specs: list[tuple[str, str, float, float, float, float, float, str]] = [
        ("c1_only_subdag_ent_hyb", "c1_plus_subdag_ent_hyb", 0.5, 0.5, 0.0, 0.0, 0.0, "sd_ent"),
        ("t0_3way_subdag_ent", "c1_plus_subdag_ent_hyb", 0.5, 0.5, 0.0, 0.0, 0.5, "sd_ent"),
        ("t0_3way_subdag_hyb", "c1_plus_subdag_ent_hyb", 0.5, 0.5, 0.0, 0.0, 0.5, "sd_hyb"),
    ]
    if have_fg3:
        arm_specs.append(("ref_fg3_3way_t0", "ref_fg3_3way", 0.5, 0.5, 0.5, 0.0, 0.0, "sd_ent"))
        arm_specs.append(("t0_4way_fg3_subdag_ent", "c1_4way_fg3_subdag", 0.5, 0.5, 0.4, 0.0, 0.4, "sd_ent"))
    if have_fg3 and have_rx:
        arm_specs.append(("ref_4way_fg3_rx_t0", "ref_4way_fg3_rx", 0.5, 0.5, 0.4, 0.4, 0.0, "sd_ent"))
        arm_specs.append(("c1_5way_fg3_rx_subdag", "c1_5way_fg3_rx_subdag", 0.5, 0.5, 0.4, 0.4, 0.0, "sd_ent"))
        arm_specs.append(("t0_5way_fg3_rx_subdag_ent", "c1_5way_fg3_rx_subdag", 0.5, 0.5, 0.35, 0.35, 0.35, "sd_ent"))
        arm_specs.append(("t0_5way_fg3_rx_subdag_bal", "c1_5way_fg3_rx_subdag", 0.45, 0.25, 0.30, 0.30, 0.30, "sd_ent"))

    all_modes: dict[str, dict[str, Any]] = {
        "v2_u3b2_c1_r2r3_t30_raw": {"placer": "r2r3_t30", "allow_r1": False, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "mg2": 0.0, "mfi": 0.0, "mfg3": 0.0, "mrx": 0.0, "msd": 0.0, "force_zero_matched": True},
        "v2_u3b2_c1_r2r3_t30_matched": {"placer": "r2r3_t30", "allow_r1": False, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "mg2": 0.5, "mfi": 0.5, "mfg3": 0.0, "mrx": 0.0, "msd": 0.0, "force_zero_matched": False},
    }
    for mk, mv in W27C.W27A_MODES.items():
        all_modes[mk] = {**mv, "placer": "sufmax_v2", "mfg3": 0.0, "mrx": 0.0, "msd": 0.0, "force_zero_matched": False}
    mode_order = ("v2_u3b2_c1_r2r3_t30_raw", "v2_u3b2_c1_r2r3_t30_matched", "v2_u2_c1_sufmax2_k1", "v2_u2_c1_sufmax2_flag", "v2_u2_c1_sufmax2_frnt", "v2_u2_c1_sufmax2_t275")

    coupled_results, parity_checks = {}, {}
    for bname in ("base_0501", "base_0501_w22b"):
        bd = base_data[bname]
        coupled_results[bname], parity_checks[bname] = {}, {}
        _log(f"\n================ Coupled U3_B2_bio + SubDAG-512 / 5-Way on `{bname}` ================")
        for mname in mode_order:
            prm_base = dict(all_modes[mname])
            ref_ev = _eval_mode_5way(obs, bd, luts["w30a_b2_baseline"], db_ch, m7_weights, presets, prm_base, n_boot=args.n_boot)
            got_m7 = ref_ev["summary"]["canon_m7"]
            if mname in EXPECTED_W30A_B2_OOF[bname]:
                exp_m7 = EXPECTED_W30A_B2_OOF[bname][mname]
                parity_checks[bname][mname] = {"got": got_m7, "exp": exp_m7, "abs_diff": round(abs(got_m7 - exp_m7), 6)}
                assert abs(got_m7 - exp_m7) <= 1e-5, f"Parity mismatch on {bname}/{mname}: {got_m7} vs {exp_m7}"
                _log(f"  [PARITY 0.00000 OK] {bname:14s} | {mname:27s}: U3_B2_bio={got_m7:.5f} (honest={ref_ev['summary']['probe2_honest_canon_m7']:.5f}, H1={ref_ev['summary']['h_top1_count']})")

            ev_cache = {"w30a_b2_baseline": ref_ev}
            mode_out = {"w30a_b2_baseline": ref_ev["summary"]}
            for aname, lut_k, mg2, mfi, mfg3, mrx, msd, sd_k in arm_specs:
                prm = dict(all_modes[mname])
                if not prm.get("force_zero_matched", False):
                    prm["mg2"], prm["mfi"], prm["mfg3"], prm["mrx"], prm["msd"] = mg2, mfi, mfg3, mrx, msd
                ev = _eval_mode_5way(obs, bd, luts[lut_k], db_ch, m7_weights, presets, prm, sd_key=sd_k, n_boot=args.n_boot)
                ev_cache[aname] = ev
                p_b2 = _paired_summary(ev, ref_ev, obs, bd, m7_weights, presets, args.n_boot, "w30a_b2")
                ent = {**ev["summary"], **p_b2}
                if "ref_4way_fg3_rx_t0" in ev_cache and aname != "ref_4way_fg3_rx_t0":
                    ent.update(_paired_summary(ev, ev_cache["ref_4way_fg3_rx_t0"], obs, bd, m7_weights, presets, args.n_boot, "4way"))
                mode_out[aname] = ent
                if mname in ("v2_u3b2_c1_r2r3_t30_raw", "v2_u3b2_c1_r2r3_t30_matched", "v2_u2_c1_sufmax2_k1"):
                    d4 = ent.get("canon_delta_vs_4way", None)
                    d4_s = f" | vs4w={d4:+.5f}" if d4 is not None else ""
                    _log(
                        f"    [{mname:27s} | {aname:26s}] m7={ent['canon_m7']:.5f}({ent['canon_delta_vs_w30a_b2']:+.5f} {ent['canon_ci95_vs_w30a_b2']}) "
                        f"honest={ent['probe2_honest_canon_m7']:.5f}({ent['probe2_honest_delta_vs_w30a_b2']:+.5f}) "
                        f"NP3B={ent['np3b_pooled_mrr']:.5f}({ent['np3b_pooled_ci_vs_w30a_b2']['delta']:+.5f}) H1={ent['h_top1_count']}{d4_s}"
                    )
            coupled_results[bname][mname] = mode_out

    report = {
        "schema_version": "w35a_subdag_mass_vnp_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "elapsed_seconds": round(time.time() - t0, 2),
        "baseline_parity_checks": parity_checks,
        "c1_oof_fits": {k: {"feat_cols": v["feat_cols"], "mean_weights_map": v["mean_weights_map"], "picked_l2": v["picked_l2"]} for k, v in fits.items()},
        "standalone_c1_mrr25": standalone_c1,
        "coupled_results": coupled_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {args.out_json} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
