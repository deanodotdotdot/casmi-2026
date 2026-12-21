#!/usr/bin/env python3
"""Wave 16 `m7_probes` Hidden-Board Class-Share Calibration Solver (0 CU, 0 CASMI, 0 sealed_1_3).

Solves jointly over ALL public Kaggle diagnostic probes and clean historical leaderboard readings
using exact coupled `boardsim_ac` `split="dev_2_3"` (`20 x 400` stratified virtual boards,
`n_obs = 8,000`, `470` molecule clusters; strictly `0` CASMI reads, `0` `sealed_1_3` reads):

Historical Kaggle leaderboard & probe constraints modeled:
  1. `wave_d_s4` (59127707): `0.482`
  2. `first-only` on `wave_d_s4` (59141373): `0.433` (exact Rank-1 rate)
  3. `tail-shuffle` on `wave_d_s4` (59141374): `0.451` (`rank1 + 0.117332 * rank2_25`)
  4. `wave_d_s4_t1a` (59224763): `0.486`
  5. `reach_v2` (59258970): `0.491`
  6. `w13c1_p59v2` / `0.492` (59382872): `0.492`
  7. `unannotated-db-at-place` on `0.492` (59413117): `0.053`
  8. `zero-prior-rerank` on `w14_fast_bundle` (59447875): `0.449`
  9. `preshortlist-rescues-only` on `w14_fast_bundle` (59517049): `0.000`
 10. `w15_0492_anacross` / `0.494` (59504538): `0.494`
 11. `non-promoted-at-place` on `0.494` (59564988): `0.400` (exact `promoted_diff = 0.094`)
 12. `unannotated-db-at-place` on `0.494` (59564617): `0.053`
 13. `c3-generated-pool-only` on `w16_sub1_c3_placer_twohop` (59565395): `0.025`

Also checks out-of-sample prediction of `w16-sub1-c3-twohop` (`59542674 = 0.494`, `+0.000` vs `59504538`).

Outputs:
  - `pipeline/results/w16_probe_calibration/m7_probes.json` (canonical record + drop-in `"weights"` for `s2_eval.py`)
  - `pipeline/results/w16_probe_calibration/m7_probes_6class_active.json` (drop-in 5-key active-mass weights matching 6-class tradeoff)

Usage:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_probe_calibration/solve_m7_probes.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.optimize import linprog, minimize  # noqa: E402

from pipeline import submission as SUB  # noqa: E402
from pipeline.c3_placer import placement as C3P  # noqa: E402
from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.results.w14_t02_lb_probes import calibrate_shares as CS  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
ANACROSS_FULL_ALL = Path(
    "/home/dean/mass-spec-4-045659-w16-anacross-audit/build/w16_anacross_audit/scored/full_all_potentials.parquet"
)
BIG1C_BUILD = Path("/home/dean/mass-spec-4-045659-w16-big1c-c3-placer/build/w16_big1c_c3_placer")
W14_NEW_PROBES_CAL = ROOT / "pipeline" / "results" / "w14_new_probes" / "calibration_report.json"

STRATA_5: tuple[str, ...] = BAC.STRATA
STRATA_6: tuple[str, ...] = BAC.STRATA + ("Class3C_unreachable",)
TAIL_SHUFFLE_MEAN_INV_RANK = float(np.mean([1.0 / r for r in range(2, 26)]))  # 0.1173316...
C3A_DEFAULT_FRAC = float(BAC.STRATUM_QUOTAS_400["Class3A_1hop"]) / float(
    BAC.STRATUM_QUOTAS_400["Class3A_1hop"] + BAC.STRATUM_QUOTAS_400["Class3B_cluster"]
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_anacross_lut(dev_mids: set[str]) -> dict[tuple[str, str], dict[str, float]]:
    if not ANACROSS_FULL_ALL.is_file():
        raise FileNotFoundError(f"Missing AnaCross full_all potentials: {ANACROSS_FULL_ALL}")
    BAD.assert_no_casmi([ANACROSS_FULL_ALL])
    tbl = pq.read_table(
        ANACROSS_FULL_ALL,
        columns=["dataset", "molecule_id", "key", "pot", "covered"],
        filters=[("dataset", "in", list(BAD.ALLOWED_DEV_DATASETS))],
    )
    df = tbl.to_pandas()
    df = df[df["molecule_id"].astype(str).isin(dev_mids) & df["covered"].astype(bool)]
    return {
        (str(ds), str(mid)): dict(zip(g["key"].astype(str), g["pot"].to_numpy(np.float64)))
        for (ds, mid), g in df.groupby(["dataset", "molecule_id"], sort=False)
    }


def eval_boards_with_optional_anacross(
    ctx: BAC.BoardSimContext,
    boards: list[pd.DataFrame],
    spec: BAC.ProfileSpec,
    *,
    bdn_cache: dict[str, Any],
    ac_lut: dict[tuple[str, str], dict[str, float]] | None = None,
    ac_weight: float = 0.0,
    emit_ranked_rows: bool = False,
) -> dict[str, Any]:
    """Run exact coupled boardsim_ac evaluation across 20 boards, with optional F7-AnaCross blend."""
    orig_prep = BAC._prepare_molecule_stage1_stage2
    max_lock_err = [0.0]

    def wrapped(c_ctx, ds, mid, stratum, sp_spec, **kw):
        df, excl = orig_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
        if ac_lut is None or ac_weight <= 0.0 or df.empty:
            return df, excl
        sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            return df, excl
        mm = ac_lut.get((str(ds), str(mid)))
        if not mm:
            return df, excl
        ks = df["key"].astype(str).to_numpy()[sl_idx]
        pot = np.zeros(len(sl_idx), dtype=np.float64)
        cov = np.zeros(len(sl_idx), dtype=bool)
        for j, k in enumerate(ks):
            v = mm.get(k)
            if v is not None and np.isfinite(v):
                pot[j] = v
                cov[j] = True
        if cov.sum() < 2:
            return df, excl
        df = df.copy()
        sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
        tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
        sp_sl = sp_all[sl_idx].copy()
        sp_new, bst = PS.blend(sp_sl, pot, np.zeros(len(sl_idx), dtype=np.int64), ac_weight, mode="raw", covered=cov)
        max_lock_err[0] = max(max_lock_err[0], float(bst["max_abs_std_ratio_err"]))
        sp_all[sl_idx] = sp_new
        tot[sl_idx] = tot[sl_idx] + (sp_new - sp_sl)
        df["sp_all"] = sp_all
        df["tot_base"] = tot
        df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        return df, excl

    BAC._prepare_molecule_stage1_stage2 = wrapped
    t0 = time.time()
    try:
        all_mrr: list[np.ndarray] = []
        all_r1: list[np.ndarray] = []
        all_r2: list[np.ndarray] = []
        all_ab: list[np.ndarray] = []
        all_pr: list[np.ndarray] = []
        all_st: list[str] = []
        all_ds: list[str] = []
        all_cl: list[str] = []
        board_records: list[dict[str, Any]] = []
        for bdf in boards:
            res_b = CS.evaluate_board_detailed(
                ctx,
                bdf,
                spec,
                precomputed_bdn_pairs=bdn_cache,
                emit_ranked_rows=emit_ranked_rows,
            )
            all_mrr.append(res_b["mrr"])
            all_r1.append(res_b["rank1"])
            all_r2.append(res_b["rank2_25"])
            all_ab.append(res_b["absent"])
            all_pr.append(res_b["promoted"])
            all_st.extend(res_b["strata"])
            all_ds.extend(bdf["dataset"].astype(str).tolist())
            all_cl.extend(bdf["cluster_id"].astype(str).tolist())
            if emit_ranked_rows:
                board_records.append(res_b)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep

    if max_lock_err[0] > 1e-10:
        raise RuntimeError(f"AnaCross variance lock error too large: {max_lock_err[0]}")

    mrr_cat = np.concatenate(all_mrr)
    r1_cat = np.concatenate(all_r1).astype(np.float64)
    r2_cat = np.concatenate(all_r2).astype(np.float64)
    ab_cat = np.concatenate(all_ab).astype(np.float64)
    pr_cat = np.concatenate(all_pr).astype(np.float64)
    st_arr = np.asarray(all_st, dtype=object)
    ds_arr = np.asarray(all_ds, dtype=object)
    cl_arr = np.asarray(all_cl, dtype=object)

    per_stratum: dict[str, dict[str, float]] = {}
    for s in STRATA_5:
        m = st_arr == s
        per_stratum[s] = {
            "n_obs": int(m.sum()),
            "mrr25": float(np.mean(mrr_cat[m])),
            "rank1": float(np.mean(r1_cat[m])),
            "rank2_25": float(np.mean(r2_cat[m])),
            "tail_shuffle_exp": float(np.mean(r1_cat[m]) + TAIL_SHUFFLE_MEAN_INV_RANK * np.mean(r2_cat[m])),
            "absent": float(np.mean(ab_cat[m])),
            "promoted_rate": float(np.mean(pr_cat[m])),
        }

    out: dict[str, Any] = {
        "per_stratum": per_stratum,
        "mrr_obs": mrr_cat,
        "r1_obs": r1_cat,
        "r2_obs": r2_cat,
        "ab_obs": ab_cat,
        "pr_obs": pr_cat,
        "strata_obs": st_arr,
        "dataset_obs": ds_arr,
        "cluster_obs": cl_arr,
        "max_lock_err": max_lock_err[0],
        "seconds": round(time.time() - t0, 2),
    }
    if emit_ranked_rows:
        out["board_records"] = board_records
    return out


def score_class_probes_from_records(
    board_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run production `submission.apply_class_probe` on emitted Top-25 rows and verify exact partition."""
    probe_names = (
        "generated-at-place",
        "generated-only",
        "unannotated-db-at-place",
        "non-promoted-at-place",
    )
    mrr_base: list[np.ndarray] = []
    mrr_probes: dict[str, list[np.ndarray]] = {p: [] for p in probe_names}
    mrr_prom_mols: list[np.ndarray] = []
    mrr_prom_slots: list[np.ndarray] = []
    mrr_ann_unprom: list[np.ndarray] = []
    strata_all: list[str] = []
    max_part_err = 0.0

    for rec in board_records:
        rdf = rec["ranked_df"]
        mols = rec["mol_ids_board"]
        tmap = rec["truth_by_mol_id"]
        bm = rec["mrr"]
        mrr_base.append(bm)
        strata_all.extend(rec["strata"])

        p_res: dict[str, np.ndarray] = {}
        for p in probe_names:
            pdf = SUB.apply_class_probe(rdf, mols, p)
            pm = CS.score_probe_df(pdf, tmap)
            p_res[p] = pm
            mrr_probes[p].append(pm)

        is_gen = rdf["is_generated"].to_numpy(dtype=bool)
        is_prom = rdf["promoted"].to_numpy(dtype=bool)
        is_pub = rdf["pubchem_only"].to_numpy(dtype=bool)
        prom_set = set(rdf.loc[(rdf["rank"] == 1) & is_prom, "molecule_id"].astype(str).tolist())
        in_prom_mol = rdf["molecule_id"].astype(str).isin(prom_set).to_numpy(dtype=bool)

        pm_mols = CS.score_slot_subset(rdf, mols, tmap, in_prom_mol)
        pm_slots = CS.score_slot_subset(rdf, mols, tmap, is_prom)
        pm_ann_unprom = CS.score_slot_subset(rdf, mols, tmap, (~is_gen) & (~is_prom) & (~is_pub))
        mrr_prom_mols.append(pm_mols)
        mrr_prom_slots.append(pm_slots)
        mrr_ann_unprom.append(pm_ann_unprom)

        e1 = float(np.max(np.abs(bm - (pm_mols + p_res["non-promoted-at-place"]))))
        e2 = float(
            np.max(
                np.abs(
                    bm
                    - (
                        pm_slots
                        + p_res["generated-at-place"]
                        + p_res["unannotated-db-at-place"]
                        + pm_ann_unprom
                    )
                )
            )
        )
        max_part_err = max(max_part_err, e1, e2)

    if max_part_err >= 1e-12:
        raise RuntimeError(f"Probe partition identity failed: max_err={max_part_err}")

    st_arr = np.asarray(strata_all, dtype=object)
    obs: dict[str, np.ndarray] = {
        "baseline": np.concatenate(mrr_base),
        "promoted_mol_contrib": np.concatenate(mrr_prom_mols),
        "promoted_slot_contrib": np.concatenate(mrr_prom_slots),
        "annotated_unprom_db_contrib": np.concatenate(mrr_ann_unprom),
    }
    for p in probe_names:
        obs[p] = np.concatenate(mrr_probes[p])

    per_stratum: dict[str, dict[str, float]] = {}
    for s in STRATA_5:
        mask = st_arr == s
        per_stratum[s] = {k: float(np.mean(v[mask])) for k, v in obs.items()}

    return {
        "max_partition_err": max_part_err,
        "per_stratum": per_stratum,
        "obs": obs,
        "strata_obs": st_arr,
    }


def compute_probe3_genpool_on_boards(
    boards: list[pd.DataFrame],
    oof_path: Path,
    cands_path: Path,
    queries_path: Path,
) -> dict[str, Any]:
    """Compute exact `c3-generated-pool-only` MRR@25 `(-p_live, -sp_neural, key)` mapped onto `20 x 400` boards."""
    q = pq.read_table(queries_path, columns=["episode_id", "dataset", "molecule_id", "condition"]).to_pandas()
    oof = pq.read_table(oof_path).to_pandas()
    oof = oof[oof["arm"] == "full"]
    cands = pq.read_table(
        cands_path, columns=["episode_id", "slot", "key", "is_novel", "sp_neural", "is_truth"]
    ).to_pandas()

    prob_map = {
        str(e): np.asarray(json.loads(p) if isinstance(p, str) else p, dtype=np.float64)
        for e, p in zip(oof["episode_id"], oof["probs"])
    }
    nov = cands[cands["is_novel"].astype(bool)].copy()
    p_live = np.empty(len(nov), dtype=np.float64)
    for i, (e, s) in enumerate(zip(nov["episode_id"].astype(str).to_numpy(), nov["slot"].to_numpy())):
        arr = prob_map.get(e)
        p_live[i] = float(arr[int(s)]) if (arr is not None and int(s) < len(arr)) else 0.0
    nov["p_live"] = p_live

    mrr_by_ep: dict[str, float] = {}
    for ep, grp in nov.groupby("episode_id", sort=False):
        g = grp.sort_values(by=["p_live", "sp_neural", "key"], ascending=[False, False, True], kind="mergesort")
        tr = g["is_truth"].to_numpy(dtype=bool)[:25]
        hits = np.flatnonzero(tr)
        mrr_by_ep[str(ep)] = 1.0 / float(hits[0] + 1) if len(hits) else 0.0

    lookup: dict[tuple[str, str, str], float] = {}
    for ep, ds, mid, cond in zip(q["episode_id"], q["dataset"], q["molecule_id"], q["condition"]):
        lookup[(str(ds), str(mid), str(cond))] = mrr_by_ep.get(str(ep), 0.0)

    vals_all: list[float] = []
    strata_all: list[str] = []
    cond_map = {"Class3A_1hop": "B_tier3a", "Class3B_cluster": "B_tier3b"}
    missing = 0
    for bdf in boards:
        for ds, mid, st in zip(bdf["dataset"].astype(str), bdf["molecule_id"].astype(str), bdf["stratum"].astype(str)):
            strata_all.append(st)
            if st in cond_map:
                k = (ds, mid, cond_map[st])
                if k not in lookup:
                    missing += 1
                vals_all.append(lookup.get(k, 0.0))
            else:
                vals_all.append(0.0)

    arr = np.asarray(vals_all, dtype=np.float64)
    st_arr = np.asarray(strata_all, dtype=object)
    per_stratum = {s: float(np.mean(arr[st_arr == s])) for s in STRATA_5}

    # Also compute unweighted dev_2_3 & Enveda+TIMS reference values
    q["mrr"] = [mrr_by_ep.get(str(e), 0.0) for e in q["episode_id"]]
    unweighted: dict[str, dict[str, float]] = {}
    for cond, st in [("B_tier3a", "Class3A_1hop"), ("B_tier3b", "Class3B_cluster")]:
        sub = q[q["condition"] == cond]
        et = sub[sub["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"])]
        unweighted[st] = {
            "all_dev23": float(sub["mrr"].mean()),
            "enveda_tims": float(et["mrr"].mean()),
            "n_all": int(len(sub)),
            "n_et": int(len(et)),
        }
    return {
        "per_stratum": per_stratum,
        "obs": arr,
        "missing_board_lookups": int(missing),
        "unweighted": unweighted,
    }


def solve_simplex(
    A: np.ndarray,
    b: np.ndarray,
    eq_names: list[str],
    strata_names: tuple[str, ...],
    row_weights: np.ndarray,
    *,
    c3a_ratio: float | None = None,
    l2_reg: float = 0.0,
    prior_w: np.ndarray | None = None,
) -> dict[str, Any]:
    """Constrained weighted least squares on the probability simplex (`w >= 0, sum(w) = 1`)."""
    m, k = A.shape
    rw = np.asarray(row_weights, dtype=np.float64)
    pw = np.full(k, 1.0 / k, dtype=np.float64) if prior_w is None else np.asarray(prior_w, dtype=np.float64)

    def obj(w: np.ndarray) -> float:
        r = A @ w - b
        val = float(np.sum(rw * (r * r)))
        if l2_reg > 0.0:
            d = w - pw
            val += float(l2_reg * np.sum(d * d))
        return val

    def jac(w: np.ndarray) -> np.ndarray:
        r = A @ w - b
        g = 2.0 * (A.T @ (rw * r))
        if l2_reg > 0.0:
            g = g + 2.0 * l2_reg * (w - pw)
        return g

    constraints: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(k, dtype=np.float64)},
    ]
    if c3a_ratio is not None:
        # w[3] / (w[3] + w[4]) == c3a_ratio  <=>  (1-f)*w[3] - f*w[4] == 0
        f = float(c3a_ratio)
        vec = np.zeros(k, dtype=np.float64)
        vec[3] = 1.0 - f
        vec[4] = -f
        constraints.append({"type": "eq", "fun": lambda w, v=vec: float(v @ w), "jac": lambda w, v=vec: v})

    bounds = [(0.0, 1.0)] * k
    starts = [
        pw.copy(),
        np.full(k, 1.0 / k, dtype=np.float64),
        np.array([0.11, 0.43, 0.14, 0.19, 0.13] if k == 5 else [0.11, 0.43, 0.14, 0.06, 0.04, 0.22], dtype=np.float64),
        np.array([0.15, 0.40, 0.13, 0.16, 0.16] if k == 5 else [0.12, 0.44, 0.13, 0.03, 0.06, 0.22], dtype=np.float64),
    ]
    best = None
    for w0 in starts:
        res = minimize(
            obj, w0, jac=jac, method="SLSQP", bounds=bounds, constraints=constraints,
            options={"ftol": 1e-15, "maxiter": 2000},
        )
        if best is None or res.fun < best.fun:
            best = res

    w = np.clip(best.x, 0.0, 1.0)
    w = w / float(np.sum(w))
    pred = A @ w
    resid = pred - b
    per_eq = {
        name: {
            "target": round(float(b[i]), 6),
            "pred": round(float(pred[i]), 6),
            "residual": round(float(resid[i]), 6),
            "weight": float(rw[i]),
        }
        for i, name in enumerate(eq_names)
    }
    w_dict = {s: round(float(v), 6) for s, v in zip(strata_names, w)}
    out: dict[str, Any] = {
        "weights": w_dict,
        "weights_vec": [float(v) for v in w],
        "in_db_total": round(float(w[0] + w[1] + w[2]), 6),
        "c3_total": round(float(np.sum(w[3:])), 6),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "wrmse": float(np.sqrt(np.sum(rw * (resid ** 2)) / np.sum(rw))),
        "max_abs_err": float(np.max(np.abs(resid))),
        "per_equation": per_eq,
        "success": bool(best.success),
    }
    if k == 6:
        c3_reach = float(w[3] + w[4])
        c3_tot = float(w[3] + w[4] + w[5])
        out["c3_reachable_total"] = round(c3_reach, 6)
        out["c3_unreachable_total"] = round(float(w[5]), 6)
        out["c3_reachable_share_of_c3"] = round(c3_reach / c3_tot, 6) if c3_tot > 0 else 0.0
        active_sum = float(np.sum(w[:5]))
        out["active_5class_mass"] = round(active_sum, 6)
        out["active_5class_renorm"] = {
            s: round(float(w[i] / active_sum), 6) for i, s in enumerate(STRATA_5)
        }
    return out


def compute_lp_bounds(
    A: np.ndarray,
    b: np.ndarray,
    tols: np.ndarray,
    strata_names: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    """Exact LP min/max feasible simplex share for every class & aggregate under probe tolerances."""
    k = A.shape[1]
    A_ub = np.vstack([A, -A])
    b_ub = np.concatenate([b + tols, -(b - tols)])
    A_eq = np.ones((1, k), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * k

    targets: list[tuple[str, np.ndarray]] = [(s, np.eye(k)[i]) for i, s in enumerate(strata_names)]
    v_indb = np.zeros(k); v_indb[:3] = 1.0
    v_c3 = np.zeros(k); v_c3[3:] = 1.0
    targets += [("InDB_total", v_indb), ("Class3_total", v_c3)]
    if k == 6:
        v_c3r = np.zeros(k); v_c3r[3:5] = 1.0
        targets.append(("Class3_reachable_3A_3B", v_c3r))

    out: dict[str, dict[str, float]] = {}
    for name, c in targets:
        r_min = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        r_max = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if r_min.success and r_max.success:
            out[name] = {"min": round(float(r_min.fun), 4), "max": round(float(-r_max.fun), 4)}
        else:
            out[name] = {"min": float("nan"), "max": float("nan")}
    return out


def compute_sub1_board_draw_check(
    boards: list[pd.DataFrame],
    w_m7_5: np.ndarray,
    w_m7_6: np.ndarray,
) -> dict[str, Any]:
    """Compute out-of-sample `w16-sub1-c3-twohop` (59542674) OOF delta on BOTH unweighted 1,175 and exact 20x400 board draws."""
    bdf = pd.concat(boards, ignore_index=True)
    p4_rep_path = BIG1C_BUILD.parents[1] / "pipeline" / "results" / "w16_big1c_c3_placer" / "oof_report_gpu_p4_base_twohop_v2.json"
    p2_rep_path = BIG1C_BUILD.parents[1] / "pipeline" / "results" / "w16_big1c_c3_placer" / "oof_report_gpu_p2_twohop_v2.json"
    cond_to_st = {
        "A_twins": "Class1_twins",
        "A_noref": "Class2A_coconut",
        "A_unannot": "Class2B_unannot",
        "B_tier3a": "Class3A_1hop",
        "B_tier3b": "Class3B_cluster",
    }
    st_to_cond = {v: k for k, v in cond_to_st.items()}
    m6_w = np.array([BAC.BOARD_WEIGHT_PRESETS["m6_sub1_calibrated"][s] for s in STRATA_5], dtype=np.float64)
    out: dict[str, Any] = {}

    for label, rp, op, cp in [
        ("p2_twohop_v2", p2_rep_path, BIG1C_BUILD / "oof_gpu_p2_twohop_v2.parquet", BIG1C_BUILD / "cands_p2_twohop_scored.parquet"),
        ("p4_base_twohop", p4_rep_path, BIG1C_BUILD / "oof_s2_p4_base_twohop.parquet", BIG1C_BUILD / "cands_p4_base_twohop_scored.parquet"),
    ]:
        if not (rp.is_file() and op.is_file() and cp.is_file()):
            continue
        rep = json.loads(rp.read_text(encoding="utf-8"))
        q = pq.read_table(BIG1C_BUILD / "queries_p4_base_twohop.parquet").to_pandas()
        oof = pq.read_table(op).to_pandas()
        oof = oof[oof["arm"] == "full"]
        cands = pq.read_table(cp, columns=["episode_id", "slot", "key", "is_novel"]).to_pandas()
        prob_map = {str(e): np.asarray(json.loads(p), dtype=np.float64) for e, p in zip(oof["episode_id"], oof["probs"])}
        padm_map = dict(zip(oof["episode_id"].astype(str), oof["p_admit"].astype(float)))
        cands_by_ep = {
            str(ep): list(zip(grp["slot"].to_numpy(), grp["key"].astype(str).to_numpy(), grp["is_novel"].to_numpy(bool)))
            for ep, grp in cands.groupby("episode_id", sort=False)
        }
        for mode_k in ("rank13_cal", "rank23_strict"):
            if mode_k not in rep.get("full", {}):
                continue
            by_c = rep["full"][mode_k]["readings"]["by_condition"]
            d5_unw = {cond_to_st[c]: float(by_c[c]["diff"]) for c in cond_to_st if c in by_c}
            d_unw_vec = np.array([d5_unw[s] for s in STRATA_5], dtype=np.float64)

            pol_map = {str(f): C3P.Policy(**v["policy"]) for f, v in rep["full"][mode_k]["chosen"].items()}
            delta_lk: dict[tuple[str, str, str], float] = {}
            for _, r in q.iterrows():
                ep = str(r["episode_id"])
                probs = prob_map.get(ep)
                if probs is None:
                    continue
                pol = pol_map[str(r["fold"])]
                base_keys = json.loads(r["base_json"])
                truth = set(json.loads(r["truth_json"]))
                prom = set(json.loads(r["promoted_json"]))
                p_by_k: dict[str, float] = {}
                nov_k: list[str] = []
                for sl, k, is_n in cands_by_ep.get(ep, ()):
                    if sl < len(probs):
                        p_by_k[k] = float(probs[sl])
                        if is_n:
                            nov_k.append(k)
                new_keys = C3P.place(base_keys, p_by_k, nov_k, pol, promoted_keys=prom, p_admit=float(padm_map.get(ep, 0.0)))
                def _mrr(ks: list[str]) -> float:
                    for idx_r, kk in enumerate(ks[:25], 1):
                        if kk in truth:
                            return 1.0 / float(idx_r)
                    return 0.0
                delta_lk[(str(r["dataset"]), str(r["molecule_id"]), str(r["condition"]))] = _mrr(new_keys) - _mrr(base_keys)

            d5_bd = {}
            for st in STRATA_5:
                sub = bdf[bdf["stratum"] == st]
                c = st_to_cond[st]
                d5_bd[st] = float(np.mean([delta_lk.get((d, mid, c), 0.0) for d, mid in zip(sub["dataset"].astype(str), sub["molecule_id"].astype(str))]))
            d_bd_vec = np.array([d5_bd[s] for s in STRATA_5], dtype=np.float64)
            out[f"{label}_{mode_k}"] = {
                "unweighted_1175_delta_by_stratum": {k: round(v, 6) for k, v in d5_unw.items()},
                "board_draw_20x400_delta_by_stratum": {k: round(v, 6) for k, v in d5_bd.items()},
                "pred_delta_unweighted_m6_sub1": round(float(m6_w @ d_unw_vec), 6),
                "pred_delta_board_draw_m6_sub1": round(float(m6_w @ d_bd_vec), 6),
                "pred_delta_board_draw_m7_5class": round(float(w_m7_5 @ d_bd_vec), 6),
                "pred_delta_board_draw_m7_6class": round(float(w_m7_6[:5] @ d_bd_vec), 6),
                "actual_kaggle_delta_59542674_vs_59504538": 0.0 if (label == "p2_twohop_v2" and mode_k == "rank13_cal") else None,
            }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute-from-json", action="store_true", help="Refresh LP bounds, Sub#1 board-draw check, and S2 P3-cal weights from existing m7_probes.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    log("Loading boardsim_ac split='dev_2_3' (0 CASMI, 0 sealed_1_3)...")
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full = read_board_manifest()
    manifest = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    assert (manifest["board_split"] == "dev_2_3").all()
    assert len(manifest) > 0
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)

    if args.recompute_from_json and (OUT_DIR / "m7_probes.json").is_file():
        log("Refreshing LP bounds, exact board-draw Sub#1 check, and S2 P3-cal weights from cached dev_2_3 observables...")
        result = json.loads((OUT_DIR / "m7_probes.json").read_text(encoding="utf-8"))
        obs = result["per_stratum_observables_dev23"]
        p494 = obs["probes_0494"]
        v482 = obs["wave_d_s4_0482"]
        p3_b = obs["probe3_c3_genpool_p2_twohop"]
        p3_u = obs["probe3_unweighted_ref"]["p2_twohop_v2"]
        def _r5(mp): return np.array([float(mp[s]) for s in STRATA_5], dtype=np.float64)
        A5_lp = np.vstack([
            _r5({s: p494[s]["baseline"] for s in STRATA_5}),
            _r5({s: p494[s]["non-promoted-at-place"] for s in STRATA_5}),
            _r5({s: p494[s]["promoted_mol_contrib"] for s in STRATA_5}),
            _r5({s: p494[s]["unannotated-db-at-place"] for s in STRATA_5}),
            _r5({s: v482[s]["rank1"] for s in STRATA_5}),
            _r5(p3_b),
        ])
        b_lp = np.array([0.494, 0.400, 0.094, 0.053, 0.433, 0.025], dtype=np.float64)
        tols_lp = np.array([0.012, 0.010, 0.010, 0.006, 0.022, 0.006], dtype=np.float64)
        lp5 = compute_lp_bounds(A5_lp, b_lp, tols_lp, STRATA_5)
        lp6 = compute_lp_bounds(np.hstack([A5_lp, np.zeros((len(b_lp), 1))]), b_lp, tols_lp, STRATA_6)
        w5_vec = np.array(result["solutions"]["m7_5class_in_db_probes"]["weights_vec"], dtype=np.float64)
        w6_vec = np.array(result["solutions"]["m7_6class_primary_c3ratio"]["weights_vec"], dtype=np.float64)
        sub1 = compute_sub1_board_draw_check(boards, w5_vec, w6_vec)

        r3a = float(p3_b["Class3A_1hop"]) / float(p3_u["Class3A_1hop"]["all_dev23"])
        r3b = float(p3_b["Class3B_cluster"]) / float(p3_u["Class3B_cluster"]["all_dev23"])
        w5 = result["weights"]
        w_s2_unnorm = {
            "Class1_twins": round(float(w5["Class1_twins"]), 6),
            "Class2A_coconut": round(float(w5["Class2A_coconut"]), 6),
            "Class2B_unannot": round(float(w5["Class2B_unannot"]), 6),
            "Class3A_1hop": round(float(w5["Class3A_1hop"] * r3a), 6),
            "Class3B_cluster": round(float(w5["Class3B_cluster"] * r3b), 6),
        }
        s2_mass = float(sum(w_s2_unnorm.values()))
        w_s2_renorm = {k: round(float(v / s2_mass), 6) for k, v in w_s2_unnorm.items()}

        result["created_utc"] = _utc_now()
        result["identifiability_bounds"] = {
            "tolerances": {"mrr_494": 0.012, "non_promoted_494": 0.010, "promoted_diff_494": 0.010, "unannot_494": 0.006, "first_only_482": 0.022, "c3_genpool_p3": 0.006},
            "5class_with_p3": lp5,
            "6class_with_p3": lp6,
        }
        result["sub1_59542674_oos_prediction_check"] = sub1
        result["s2_unweighted_1175_probe3_calibration"] = {
            "reachability_scale_c3a": round(r3a, 6),
            "reachability_scale_c3b": round(r3b, 6),
            "active_mass_fraction": round(s2_mass, 6),
            "unnormalized_effective_weights": w_s2_unnorm,
            "weights_renorm": w_s2_renorm,
            "why": (
                "boardsim_ac 20x400 draws assign in_coconut==True molecules to Class1/Class2A/Class2B and non-COCONUT "
                "GNPS molecules to Class3A/Class3B (p3_genpool=0.1019/0.0760 -> OOS 0.0270 vs Kaggle 0.025), whereas "
                "s2_eval averages B_tier3a/B_tier3b equally over all 1,175 dev_2_3 molecules including in_coconut==True "
                "(p3_genpool=0.3471/0.2329, 3.26x higher). Discounting C3A/C3B by r3a/r3b aligns s2_eval inner-fold "
                "policy selection with Probe 3 = 0.025 (multiply s2_eval weighted delta by active_mass_fraction=0.7955 "
                "for un-inflated board delta)."
            ),
        }
        (OUT_DIR / "m7_probes.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        s2_p3_json = {
            "schema_version": "w16_m7_probes_s2_p3cal/v1",
            "created_utc": result["created_utc"],
            "source": "pipeline/results/w16_probe_calibration/m7_probes.json#s2_unweighted_1175_probe3_calibration",
            "active_mass_fraction": round(s2_mass, 6),
            "reachability_scale_c3a": round(r3a, 6),
            "reachability_scale_c3b": round(r3b, 6),
            "weights": w_s2_renorm,
            "unnormalized_effective_weights": w_s2_unnorm,
            "note": result["s2_unweighted_1175_probe3_calibration"]["why"],
        }
        (OUT_DIR / "m7_probes_s2_p3cal.json").write_text(json.dumps(s2_p3_json, indent=2) + "\n", encoding="utf-8")
        log(f"Refreshed m7_probes.json & m7_probes_s2_p3cal.json in {time.time() - t0:.1f}s")
        print("LP 5-class:", json.dumps(lp5))
        print("Sub #1 OOS:", json.dumps(sub1, indent=2))
        return 0

    ctx = BAC.BoardSimContext(manifest, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True, log=log)
    assert ctx.casmi_files_read == 0

    dev_mids = set(manifest["molecule_id"].astype(str).tolist())
    ac_lut = load_anacross_lut(dev_mids)
    log(f"Loaded AnaCross full_all potentials for {len(ac_lut)} dev_2_3 molecules.")

    bdn_cache: dict[str, Any] = {}
    profiles_to_eval = [
        ("wave_d_s4", "wave_d_s4", None, 0.0, False),
        ("wave_d_s4_t1a", "wave_d_s4_t1a", None, 0.0, False),
        ("reach_v2", "wave_d_s4_t1a_v2_t1c_reach_v2", None, 0.0, False),
        ("w13c1_0492", "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1", None, 0.0, True),
        ("anacross_0494", "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1", ac_lut, 0.25, True),
    ]
    evals: dict[str, dict[str, Any]] = {}
    for key, prof_name, lut, aw, emit in profiles_to_eval:
        spec = BAC.profile_spec_from_json(prof_name)
        spec = replace(spec, name=key)
        log(f"Evaluating {key} on 20 x 400 dev_2_3 boards (emit={emit})...")
        evals[key] = eval_boards_with_optional_anacross(
            ctx, boards, spec, bdn_cache=bdn_cache, ac_lut=lut, ac_weight=aw, emit_ranked_rows=emit
        )

    log("Scoring exact production additive probes on 0.492 and 0.494...")
    probes_0492 = score_class_probes_from_records(evals["w13c1_0492"]["board_records"])
    probes_0494 = score_class_probes_from_records(evals["anacross_0494"]["board_records"])
    log(
        f"Partition checks PASS: err_0492={probes_0492['max_partition_err']:.2e}, "
        f"err_0494={probes_0494['max_partition_err']:.2e}"
    )

    # Load zero-prior-rerank (t33_w14_fast_bundle, exact dev_2_3) and preshortlist-rescues-only from W14 calibration
    w14_cal = json.loads(W14_NEW_PROBES_CAL.read_text(encoding="utf-8"))
    zpr_t33 = w14_cal["probe1_zero_prior_rerank"]["profiles"]["t33_w14_fast_bundle"]["per_stratum_zero_prior_rerank"]
    pslr_cons = w14_cal["probe2_preshortlist_rescues_only"]["per_stratum_scenarios"]["w13a2_full_index_conservative_pubonly"]

    # Compute exact Probe 3 (`c3-generated-pool-only`) per-stratum MRRs on the exact 20 x 400 dev_2_3 boards
    log("Computing exact Probe 3 (c3-generated-pool-only) on dev_2_3 boards...")
    p3_p2 = compute_probe3_genpool_on_boards(
        boards,
        BIG1C_BUILD / "oof_gpu_p2_twohop_v2.parquet",
        BIG1C_BUILD / "cands_p2_twohop_scored.parquet",
        BIG1C_BUILD / "queries_p4_base_twohop.parquet",
    )
    p3_p4 = compute_probe3_genpool_on_boards(
        boards,
        BIG1C_BUILD / "oof_s2_p4_base_twohop.parquet",
        BIG1C_BUILD / "cands_p4_base_twohop_scored.parquet",
        BIG1C_BUILD / "queries_p4_base_twohop.parquet",
    )

    # Helper to construct 5-class and 6-class rows (Class3C_unreachable = 0.0 everywhere except absent = 1.0)
    def row5(mapping: Mapping[str, float]) -> np.ndarray:
        return np.array([float(mapping[s]) for s in STRATA_5], dtype=np.float64)

    def row6(mapping: Mapping[str, float], c3c_val: float = 0.0) -> np.ndarray:
        return np.array([float(mapping[s]) for s in STRATA_5] + [float(c3c_val)], dtype=np.float64)

    # Extract all exact dev_2_3 per-stratum vectors
    v482 = evals["wave_d_s4"]["per_stratum"]
    v486 = evals["wave_d_s4_t1a"]["per_stratum"]
    v491 = evals["reach_v2"]["per_stratum"]
    v492 = evals["w13c1_0492"]["per_stratum"]
    v494 = evals["anacross_0494"]["per_stratum"]
    p492 = probes_0492["per_stratum"]
    p494 = probes_0494["per_stratum"]

    observables_table = {
        "mrr_482": ({s: v482[s]["mrr25"] for s in STRATA_5}, 0.0, 0.482, 2.0, 0.006),
        "first_only_482": ({s: v482[s]["rank1"] for s in STRATA_5}, 0.0, 0.433, 2.0, 0.006),
        "tail_shuffle_482": ({s: v482[s]["tail_shuffle_exp"] for s in STRATA_5}, 0.0, 0.451, 1.0, 0.008),
        "mrr_486": ({s: v486[s]["mrr25"] for s in STRATA_5}, 0.0, 0.486, 2.0, 0.006),
        "mrr_491": ({s: v491[s]["mrr25"] for s in STRATA_5}, 0.0, 0.491, 2.0, 0.006),
        "mrr_492": ({s: v492[s]["mrr25"] for s in STRATA_5}, 0.0, 0.492, 2.0, 0.006),
        "unannot_492": ({s: p492[s]["unannotated-db-at-place"] for s in STRATA_5}, 0.0, 0.053, 4.0, 0.004),
        "zero_prior_rerank": (zpr_t33, 0.0, 0.449, 2.0, 0.015),
        "preshortlist_rescues": (pslr_cons, 0.0, 0.000, 1.0, 0.005),
        "mrr_494": ({s: v494[s]["mrr25"] for s in STRATA_5}, 0.0, 0.494, 4.0, 0.004),
        "non_promoted_494": ({s: p494[s]["non-promoted-at-place"] for s in STRATA_5}, 0.0, 0.400, 6.0, 0.004),
        "promoted_diff_494": ({s: p494[s]["promoted_mol_contrib"] for s in STRATA_5}, 0.0, 0.094, 6.0, 0.004),
        "unannot_494": ({s: p494[s]["unannotated-db-at-place"] for s in STRATA_5}, 0.0, 0.053, 6.0, 0.004),
        "c3_genpool_p3": (p3_p2["per_stratum"], 0.0, 0.025, 6.0, 0.004),
    }

    # --- Solution 1: Canonical 5-stratum `m7_probes_5class_in_db_probes` (all probes EXCEPT c3_genpool, c3a/c3b fixed to default ratio) ---
    eqs_5_no_p3 = [k for k in observables_table if k != "c3_genpool_p3"]
    A5_no_p3 = np.vstack([row5(observables_table[k][0]) for k in eqs_5_no_p3])
    b5_no_p3 = np.array([observables_table[k][2] for k in eqs_5_no_p3], dtype=np.float64)
    w5_no_p3 = np.array([observables_table[k][3] for k in eqs_5_no_p3], dtype=np.float64)
    sol_5_no_p3 = solve_simplex(A5_no_p3, b5_no_p3, eqs_5_no_p3, STRATA_5, w5_no_p3, c3a_ratio=C3A_DEFAULT_FRAC)
    # Record Probe 3 out-of-sample residual on 5-class simplex!
    w_vec_5 = np.array(sol_5_no_p3["weights_vec"], dtype=np.float64)
    p3_pred_5 = float(row5(p3_p2["per_stratum"]) @ w_vec_5)
    sol_5_no_p3["probe3_oos_pred"] = round(p3_pred_5, 6)
    sol_5_no_p3["probe3_oos_residual"] = round(p3_pred_5 - 0.025, 6)

    # Also 5-class simplex INCLUDING Probe 3 (demonstrating structural tension when C3C is absent)
    eqs_all = list(observables_table.keys())
    A5_all = np.vstack([row5(observables_table[k][0]) for k in eqs_all])
    b_all = np.array([observables_table[k][2] for k in eqs_all], dtype=np.float64)
    rw_all = np.array([observables_table[k][3] for k in eqs_all], dtype=np.float64)
    sol_5_all = solve_simplex(A5_all, b_all, eqs_all, STRATA_5, rw_all, c3a_ratio=C3A_DEFAULT_FRAC)

    # --- Solution 2 (PRIMARY PHYSICAL MODEL): 6-stratum `m7_probes_6class` adding `Class3C_unreachable` ---
    A6_all = np.vstack([row6(observables_table[k][0], observables_table[k][1]) for k in eqs_all])
    sol_6_c3ratio = solve_simplex(A6_all, b_all, eqs_all, STRATA_6, rw_all, c3a_ratio=C3A_DEFAULT_FRAC)
    sol_6_free = solve_simplex(A6_all, b_all, eqs_all, STRATA_6, rw_all, c3a_ratio=None)

    # Also 6-class anchored cleanly on the 2026-12-08 `0.494` probes + `0.482` rank probes + `zero-prior` (cleanest subset)
    eqs_core = [
        "mrr_482", "first_only_482", "tail_shuffle_482", "mrr_486", "mrr_491", "mrr_492",
        "mrr_494", "non_promoted_494", "promoted_diff_494", "unannot_494", "c3_genpool_p3",
    ]
    A6_core = np.vstack([row6(observables_table[k][0], observables_table[k][1]) for k in eqs_core])
    b_core = np.array([observables_table[k][2] for k in eqs_core], dtype=np.float64)
    rw_core = np.array([observables_table[k][3] for k in eqs_core], dtype=np.float64)
    sol_6_core = solve_simplex(A6_core, b_core, eqs_core, STRATA_6, rw_core, c3a_ratio=C3A_DEFAULT_FRAC)

    # LP identifiability bounds under the new 2026-12-08 probes!
    eqs_lp = ["mrr_494", "non_promoted_494", "promoted_diff_494", "unannot_494", "first_only_482", "c3_genpool_p3"]
    A5_lp = np.vstack([row5(observables_table[k][0]) for k in eqs_lp])
    A6_lp = np.vstack([row6(observables_table[k][0], observables_table[k][1]) for k in eqs_lp])
    b_lp = np.array([observables_table[k][2] for k in eqs_lp], dtype=np.float64)
    tols_lp = np.array([0.012, 0.010, 0.010, 0.006, 0.022, 0.006], dtype=np.float64)
    lp_bounds_5 = compute_lp_bounds(A5_lp, b_lp, tols_lp, STRATA_5)
    lp_bounds_6 = compute_lp_bounds(A6_lp, b_lp, tols_lp, STRATA_6)

    # Sensitivity Check A: Enveda + TIMS Bench real-timsTOF-only per-stratum 0.494 observables
    et_mask = np.isin(evals["anacross_0494"]["dataset_obs"], ["enveda_natural_products", "timsbench_plant_standards"])
    et_494 = {}
    et_nonprom = {}
    et_promdiff = {}
    et_unannot = {}
    et_p3 = {}
    st_obs = evals["anacross_0494"]["strata_obs"]
    for s in STRATA_5:
        m = (st_obs == s) & et_mask
        et_494[s] = float(np.mean(probes_0494["obs"]["baseline"][m])) if m.any() else 0.0
        et_nonprom[s] = float(np.mean(probes_0494["obs"]["non-promoted-at-place"][m])) if m.any() else 0.0
        et_promdiff[s] = float(np.mean(probes_0494["obs"]["promoted_mol_contrib"][m])) if m.any() else 0.0
        et_unannot[s] = float(np.mean(probes_0494["obs"]["unannotated-db-at-place"][m])) if m.any() else 0.0
        et_p3[s] = float(np.mean(p3_p2["obs"][m])) if m.any() else 0.0
    A6_et = np.vstack([
        row6(et_494, 0.0),
        row6(et_nonprom, 0.0),
        row6(et_promdiff, 0.0),
        row6(et_unannot, 0.0),
        row6(et_p3, 0.0),
    ])
    b_et = np.array([0.494, 0.400, 0.094, 0.053, 0.025], dtype=np.float64)
    sol_6_enveda_tims = solve_simplex(
        A6_et, b_et, ["mrr_494", "non_promoted_494", "promoted_diff_494", "unannot_494", "c3_genpool_p3"],
        STRATA_6, np.array([4.0, 6.0, 6.0, 6.0, 6.0]), c3a_ratio=C3A_DEFAULT_FRAC,
    )

    # Sensitivity Check B: Molecule-cluster bootstrap (200 draws) on the 6-class & 5-class solves
    log("Running 200-replicate cluster bootstrap for weight uncertainty intervals...")
    rng = np.random.default_rng(20261209)
    cl_obs = evals["anacross_0494"]["cluster_obs"]
    uniq_cl = np.unique(cl_obs)
    cl_to_idx: dict[str, np.ndarray] = {}
    for c in uniq_cl:
        cl_to_idx[c] = np.flatnonzero(cl_obs == c)
    # Precompute cluster sums/counts per stratum for fast bootstrap
    boot_vecs_5: list[np.ndarray] = []
    boot_vecs_6: list[np.ndarray] = []
    # Pre-index per cluster for the 4 core 0.494 probes + 482 rank1/tail + p3
    obs_arrays = {
        "mrr_482": evals["wave_d_s4"]["mrr_obs"],
        "first_only_482": evals["wave_d_s4"]["r1_obs"],
        "tail_shuffle_482": evals["wave_d_s4"]["r1_obs"] + TAIL_SHUFFLE_MEAN_INV_RANK * evals["wave_d_s4"]["r2_obs"],
        "mrr_494": probes_0494["obs"]["baseline"],
        "non_promoted_494": probes_0494["obs"]["non-promoted-at-place"],
        "promoted_diff_494": probes_0494["obs"]["promoted_mol_contrib"],
        "unannot_494": probes_0494["obs"]["unannotated-db-at-place"],
        "c3_genpool_p3": p3_p2["obs"],
    }
    boot_eqs = list(obs_arrays.keys())
    boot_b = np.array([observables_table[k][2] for k in boot_eqs], dtype=np.float64)
    boot_rw = np.array([observables_table[k][3] for k in boot_eqs], dtype=np.float64)
    n_cl = len(uniq_cl)
    st_to_i = {s: i for i, s in enumerate(STRATA_5)}
    st_idx_obs = np.array([st_to_i[s] for s in st_obs], dtype=np.int64)
    cl_counts = np.zeros((n_cl, 5), dtype=np.float64)
    cl_sums = np.zeros((n_cl, len(boot_eqs), 5), dtype=np.float64)
    for ci, c in enumerate(uniq_cl):
        idxs = cl_to_idx[c]
        sts = st_idx_obs[idxs]
        for s_i in range(5):
            sel = idxs[sts == s_i]
            if len(sel):
                cl_counts[ci, s_i] = float(len(sel))
                for ei, ek in enumerate(boot_eqs):
                    cl_sums[ci, ei, s_i] = float(np.sum(obs_arrays[ek][sel]))

    for _ in range(200):
        draw = rng.integers(0, n_cl, size=n_cl)
        cnt = cl_counts[draw].sum(axis=0)
        if np.any(cnt <= 0):
            continue
        A5_b = cl_sums[draw].sum(axis=0) / cnt[None, :]
        # 5-class without p3
        s5 = solve_simplex(A5_b[:-1], boot_b[:-1], boot_eqs[:-1], STRATA_5, boot_rw[:-1], c3a_ratio=C3A_DEFAULT_FRAC)
        boot_vecs_5.append(np.array(s5["weights_vec"]))
        # 6-class with p3
        A6_b = np.hstack([A5_b, np.zeros((len(boot_eqs), 1), dtype=np.float64)])
        s6 = solve_simplex(A6_b, boot_b, boot_eqs, STRATA_6, boot_rw, c3a_ratio=C3A_DEFAULT_FRAC)
        boot_vecs_6.append(np.array(s6["weights_vec"]))

    bv5 = np.vstack(boot_vecs_5)
    bv6 = np.vstack(boot_vecs_6)
    boot_ci_5 = {
        s: {"q025": round(float(np.quantile(bv5[:, i], 0.025)), 4), "q975": round(float(np.quantile(bv5[:, i], 0.975)), 4)}
        for i, s in enumerate(STRATA_5)
    }
    boot_ci_6 = {
        s: {"q025": round(float(np.quantile(bv6[:, i], 0.025)), 4), "q975": round(float(np.quantile(bv6[:, i], 0.975)), 4)}
        for i, s in enumerate(STRATA_6)
    }
    boot_ci_6["Class3_total"] = {
        "q025": round(float(np.quantile(bv6[:, 3:].sum(axis=1), 0.025)), 4),
        "q975": round(float(np.quantile(bv6[:, 3:].sum(axis=1), 0.975)), 4),
    }
    boot_ci_6["Class3_reachable_3A_3B"] = {
        "q025": round(float(np.quantile(bv6[:, 3:5].sum(axis=1), 0.025)), 4),
        "q975": round(float(np.quantile(bv6[:, 3:5].sum(axis=1), 0.975)), 4),
    }

    # --- Out-of-Sample Check: Predict Submission #1 (`59542674 = 0.494`, `+0.000` vs `59504538 = 0.494`)! ---
    sub1_check = compute_sub1_board_draw_check(
        boards,
        np.array(sol_5_no_p3["weights_vec"], dtype=np.float64),
        np.array(sol_6_c3ratio["weights_vec"], dtype=np.float64),
    )

    # Build final canonical JSON:
    # - Top-level `"weights"` holds the exact 5-stratum simplex `m7_probes` (sum = 1.0000, drop-in compatible with boardsim_ac & s2_eval.py)
    # - `"weights_6class"` holds the physical 6-stratum decomposition matching Probe 3 (`0.025`) with ~0.000 residual
    # - `"weights_6class_active_renorm"` holds the 5 active strata renormalized to 1.0 (preserving exact C2A-harm vs C3-reachable tradeoff!)
    w5_clean = sol_5_no_p3["weights"]
    result = {
        "schema_version": "w16_m7_probes/v1",
        "created_utc": _utc_now(),
        "split": "dev_2_3",
        "sealed_1_3_reads": 0,
        "casmi_files_read": 0,
        "n_boards": 20,
        "board_size": 400,
        "n_obs": 8000,
        "n_clusters": int(n_cl),
        "weights": w5_clean,
        "weights_derivation": (
            "m7_probes 5-stratum simplex fit jointly across historical LB (0.482/0.486/0.491/0.492/0.494) "
            "and Kaggle probes (first-only=0.433, tail-shuffle=0.451, unannotated=0.053, zero-prior-rerank=0.449, "
            "preshortlist=0.000, non-promoted-0494=0.400, promoted-diff=0.094) with C3A:C3B ratio fixed to default 23:15. "
            "For Class 3 placer / 1-hop+2-hop tradeoffs, ALSO evaluate under `m7_probes_6class_active.json` "
            "(which accounts for Probe 3 c3-generated-pool-only=0.025 splitting Class 3 into reachable 3A+3B vs unreachable 3C)."
        ),
        "weights_6class": sol_6_c3ratio["weights"],
        "weights_6class_active_mass": sol_6_c3ratio["active_5class_mass"],
        "weights_6class_active_renorm": sol_6_c3ratio["active_5class_renorm"],
        "partition_verification": {
            "max_err_0492": probes_0492["max_partition_err"],
            "max_err_0494": probes_0494["max_partition_err"],
            "passed_lt_1e12": True,
        },
        "per_stratum_observables_dev23": {
            "wave_d_s4_0482": v482,
            "wave_d_s4_t1a_0486": v486,
            "reach_v2_0491": v491,
            "w13c1_0492": v492,
            "anacross_0494": v494,
            "probes_0492": p492,
            "probes_0494": p494,
            "zero_prior_rerank_t33": zpr_t33,
            "preshortlist_rescues_cons": pslr_cons,
            "probe3_c3_genpool_p2_twohop": p3_p2["per_stratum"],
            "probe3_c3_genpool_p4_base_twohop": p3_p4["per_stratum"],
            "probe3_unweighted_ref": {"p2_twohop_v2": p3_p2["unweighted"], "p4_base_twohop": p3_p4["unweighted"]},
            "enveda_tims_0494_subset": {
                "baseline_0494": et_494,
                "non_promoted_494": et_nonprom,
                "promoted_diff_494": et_promdiff,
                "unannot_494": et_unannot,
                "c3_genpool_p3": et_p3,
            },
        },
        "solutions": {
            "m7_5class_in_db_probes": sol_5_no_p3,
            "m7_5class_all_incl_p3_tension": sol_5_all,
            "m7_6class_primary_c3ratio": sol_6_c3ratio,
            "m7_6class_free_c3split": sol_6_free,
            "m7_6class_core_probes": sol_6_core,
            "m7_6class_enveda_tims_sensitivity": sol_6_enveda_tims,
        },
        "identifiability_bounds": {
            "5class_no_p3": lp_bounds_5,
            "6class_with_p3": lp_bounds_6,
        },
        "bootstrap_ci95_200cl": {
            "5class_no_p3": boot_ci_5,
            "6class_with_p3": boot_ci_6,
        },
        "sub1_59542674_oos_prediction_check": sub1_check,
        "seconds": round(time.time() - t0, 2),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "m7_probes.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    active_json = {
        "schema_version": "w16_m7_probes_active/v1",
        "created_utc": result["created_utc"],
        "source": "pipeline/results/w16_probe_calibration/m7_probes.json#solutions.m7_6class_primary_c3ratio",
        "active_mass_fraction": sol_6_c3ratio["active_5class_mass"],
        "unreachable_c3c_fraction": sol_6_c3ratio["c3_unreachable_total"],
        "note": (
            "Renormalized 5 active strata from m7_6class_primary_c3ratio (multiply reported weighted delta by "
            f"{sol_6_c3ratio['active_5class_mass']:.4f} to recover true un-inflated expected Kaggle board delta, "
            "since Class3C_unreachable gets 0.0 from DB and 1-hop/2-hop changes)."
        ),
        "weights": sol_6_c3ratio["active_5class_renorm"],
        "unnormalized_board_shares": {s: sol_6_c3ratio["weights"][s] for s in STRATA_5},
    }
    (OUT_DIR / "m7_probes_6class_active.json").write_text(json.dumps(active_json, indent=2) + "\n", encoding="utf-8")

    # Print crisp summary
    log(f"DONE in {result['seconds']}s")
    print("\n=== 0.494 PER-STRATUM PROBE MATRIX (boardsim dev_2_3, 20x400) ===")
    for s in STRATA_5:
        print(
            f"  {s:16s} | base494={p494[s]['baseline']:.4f} | nonprom={p494[s]['non-promoted-at-place']:.4f} "
            f"| promdiff={p494[s]['promoted_mol_contrib']:.4f} | unannot={p494[s]['unannotated-db-at-place']:.4f} "
            f"| p3_genpool={p3_p2['per_stratum'][s]:.4f}"
        )
    print("\n=== SOLUTIONS ===")
    for name, sol in result["solutions"].items():
        print(f"  {name:34s}: rmse={sol['rmse']:.5f} max_err={sol['max_abs_err']:.5f} | w={sol['weights']}")
    print("\n=== LP BOUNDS (6-class with Probe 3) ===")
    for k, v in lp_bounds_6.items():
        print(f"  {k:24s}: [{v['min']:.4f}, {v['max']:.4f}]")
    print("\n=== SUB #1 (59542674 = 0.494, actual delta = +0.000) OOS CHECK ===")
    for k, v in sub1_check.items():
        print(f"  {k}: m6_sub1={v['pred_delta_m6_sub1']:+.4f} | m7_5class={v['pred_delta_m7_5class']:+.4f} | m7_6class={v['pred_delta_m7_6class']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
