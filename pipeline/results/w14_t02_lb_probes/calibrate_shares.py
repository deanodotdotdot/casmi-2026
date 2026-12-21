"""Wave 14 T02: Measurement M6 (Algebraic Hidden-Board Class-Share Solver) & M12 (Exact Additive Probe Calibration).

Runs strictly on local CPU (0 CU, 0 CASMI reads) over `boardsim_ac` (20 x 400 unseen real Bruker timsTOF
natural-product virtual boards, 1,424 unique molecule clusters):

1. Measurement M6 (Algebraic Class-Share Solver):
   - Evaluates the 4 historical Kaggle-calibrated profiles (`wave_d_s4` 0.482, `wave_d_s4_t1a` 0.486,
     `wave_d_s4_t1a_v2_t1c_reach_v2` 0.491, `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb` 0.492) on
     `boardsim_ac` to extract per-class `(Rank 1, Ranks 2-25, Absent, MRR@25)` vectors for the 5 strata
     `(Class1_twins, Class2A_coconut, Class2B_unannot, Class3A_1hop, Class3B_cluster)`.
   - Solves on the probability simplex (`w >= 0, sum(w) = 1`) via constrained least squares (`SLSQP`)
     for `(w_C1, w_C2A, w_C2B, w_C3A, w_C3B)` reproducing `probes_2026-11-30.json`
     `[43.3% Rank 1, 15.3% Ranks 2-25, 41.4% Absent]` and the `0.482` / `0.486` / `0.491` / `0.492`
     historical public-board scores.
   - Computes exact simplex identifiability bounds (min/max feasible `w_c` within probe rounding/SE)
     demonstrating the remaining Class 1 <-> Class 2A <-> Class 2B degeneracy broken by the 4 new probes.

2. Measurement M12 (Exact Additive Partition Verification & Expected Probe Readings):
   - Emits the exact Top-25 ranked candidate list (with `is_generated`, `promoted`, `specialist_prob`,
     `score`, and `pubchem_only` respecting Class 2B annotation masking) for all 8,000 board-molecule
     observations under the `0.492` baseline profile (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb`).
   - Runs production `pipeline.submission.apply_class_probe(...)` for all 4 new `NO_SEED_PROBES`:
       * `generated-at-place`
       * `generated-only`
       * `unannotated-db-at-place`
       * `non-promoted-at-place`
   - Verifies exact additive partitioning (`max_partition_err < 1e-12`) molecule-by-molecule and board-by-board.
   - Projects expected zero-noise public-board probe readings under both `boardsim_ac` default strata
     and `M6` solved hidden-board class shares.

Usage:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w14_t02_lb_probes/calibrate_shares.py
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linprog, minimize  # noqa: E402

from pipeline import submission as SUB  # noqa: E402
from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
PROBES_NOV30_PATH = ROOT / "pipeline" / "results" / "board_probes" / "probes_2026-11-30.json"

STRATA: tuple[str, ...] = BAC.STRATA
DEFAULT_SHARES = np.array([BAC.STRATUM_QUOTAS_400[s] / 400.0 for s in STRATA], dtype=np.float64)

HISTORICAL_PROFILES: tuple[tuple[str, float], ...] = (
    ("wave_d_s4", 0.482),
    ("wave_d_s4_t1a", 0.486),
    ("wave_d_s4_t1a_v2_t1c_reach_v2", 0.491),
    ("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb", 0.492),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mrr_and_rank(keys_ranked: Sequence[str], truth_keys: set[str], k: int = BAC.CUT) -> tuple[float, int | None]:
    for r, key in enumerate(keys_ranked[:k], start=1):
        if key in truth_keys:
            return 1.0 / float(r), r
    return 0.0, None


def _is_annotated_key(
    key: str,
    flags_by_key: Mapping[str, Mapping[str, Any]],
    *,
    mask_truth_keys: set[str] | None = None,
) -> bool:
    if mask_truth_keys is not None and key in mask_truth_keys:
        return False
    rec = flags_by_key.get(key)
    if not rec:
        return False
    return any(bool(rec.get(f, False)) for f in rank_score.ANNOTATION_FLAGS)


def evaluate_board_detailed(
    ctx: BAC.BoardSimContext,
    board_df: pd.DataFrame,
    spec: BAC.ProfileSpec,
    *,
    precomputed_bdn_pairs: dict[str, Any] | None = None,
    emit_ranked_rows: bool = False,
) -> dict[str, Any]:
    """Run coupled Stages 1->5 on one 400-molecule board, returning exact rank buckets & optional Top-25 rows."""
    n_mol = len(board_df)
    mol_pairs: list[tuple[str, str]] = [
        (str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])
    ]
    strata_arr: list[str] = board_df["stratum"].astype(str).tolist()
    board_id = int(board_df["board_id"].iat[0]) if "board_id" in board_df.columns else 0

    dfs: list[pd.DataFrame] = []
    exclusions: list[set[str]] = []
    lib_list: list[np.ndarray] = []
    cut_list: list[np.ndarray] = []
    for (ds, mid), stratum in zip(mol_pairs, strata_arr):
        df_m, excl = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
        dfs.append(df_m)
        exclusions.append(excl)
        is_twins = stratum == "Class1_twins"
        is_light = ctx.mol_info[(ds, mid)]["is_light_le348"]
        lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec, is_twins=is_twins, is_light_le348=is_light)
        lib_list.append(lib_m)
        cut_list.append(cut_m)

    lens = [len(d) for d in dfs]
    offsets = np.cumsum([0] + lens)
    total_rows = int(offsets[-1])

    if total_rows > 0:
        mol_arr = np.repeat(np.arange(n_mol, dtype=np.int64), lens)
        tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
        frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
        keys_arr = np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)])
        smiles_arr = np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)])
        fkeys_arr = np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)])
        lib_arr = np.concatenate([x for x in lib_list if len(x)])
        cut_arr = np.concatenate([x for x in cut_list if len(x)])
    else:
        mol_arr = np.zeros(0, dtype=np.int64)
        tot_arr = np.zeros(0, dtype=np.float64)
        frank_arr = np.zeros(0, dtype=np.int32)
        keys_arr = np.zeros(0, dtype=object)
        smiles_arr = np.zeros(0, dtype=object)
        fkeys_arr = np.zeros(0, dtype=np.uint64)
        lib_arr = np.zeros(0, dtype=np.float64)
        cut_arr = np.zeros(0, dtype=np.float64)

    if spec.batch_delta_net and total_rows > 0 and n_mol >= 2:
        cfg_bdn = BDN.RECOMMENDED_CONFIG
        spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
        bkey = f"board_{board_id}"
        if precomputed_bdn_pairs is not None and bkey in precomputed_bdn_pairs:
            precomp = {"__all__": precomputed_bdn_pairs[bkey]}
        else:
            pairs = BDN.compute_batch_pairs(
                spectra_list,
                sim_mode=cfg_bdn.sim_mode,
                min_matched=cfg_bdn.min_matched,
                window_da=cfg_bdn.window_da,
            )
            if precomputed_bdn_pairs is not None:
                precomputed_bdn_pairs[bkey] = pairs
            precomp = {"__all__": pairs}
        tot_arr, _ = BDN.apply_batch_delta_network(
            mol_arr=mol_arr,
            n_mol=n_mol,
            mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
            tot=tot_arr,
            frank=frank_arr,
            keys=keys_arr,
            smiles=smiles_arr,
            formula_key=fkeys_arr,
            spectra=spectra_list,
            lib_sim=lib_arr,
            lib_cut=cut_arr,
            batch_ids=None,
            config=cfg_bdn,
            precomputed_batch_pairs=precomp,
        )

    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir) if (spec.deep_reach and spec.deep_reach_specialist_dir) else None
    spec_sh = (
        ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
        if (spec.deep_reach and spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0)
        else None
    )
    policy = spec.build_admission_policy() if spec.deep_reach else None

    mrr_out = np.zeros(n_mol, dtype=np.float64)
    rank1_out = np.zeros(n_mol, dtype=bool)
    rank2_25_out = np.zeros(n_mol, dtype=bool)
    absent_out = np.zeros(n_mol, dtype=bool)
    promoted_out = np.zeros(n_mol, dtype=bool)

    ranked_rows: list[dict[str, Any]] = []
    mol_ids_board: list[str] = []
    truth_by_mol_id: dict[str, set[str]] = {}

    for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
        bm_id = f"b{board_id:02d}_{i:03d}_{ds}:{mid}"
        mol_ids_board.append(bm_id)
        info = ctx.mol_info[(ds, mid)]
        tkeys = info["truth_keys"]
        truth_by_mol_id[bm_id] = tkeys
        st, en = int(offsets[i]), int(offsets[i + 1])
        df_m = dfs[i]

        if en <= st:
            mrr_out[i] = 0.0
            absent_out[i] = True
            continue

        tot_m = tot_arr[st:en]
        frank_m = frank_arr[st:en]
        lib_m = lib_arr[st:en]
        cut_m = cut_arr[st:en]
        mol0 = np.zeros(en - st, dtype=np.int64)
        perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
        promoted_out[i] = bool(prom.any())

        top_perm = perm[: BAC.CUT]
        mask_tkeys = tkeys if stratum == "Class2B_unannot" else None

        sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
        f_m = df_m["formula"].to_numpy(dtype=np.float64)
        fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
        prior_m = df_m["prior"].to_numpy(dtype=np.float64)

        known_rows: list[dict[str, Any]] = []
        fk_to_f: dict[int, tuple[float, int]] = {}
        for rnk, idx in enumerate(top_perm, start=1):
            ii = int(idx)
            fki = int(fk_m[ii])
            if fki not in fk_to_f:
                fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
            k_str = str(df_m["key"].iat[ii])
            smi_str = str(df_m["smiles"].iat[ii])
            known_rows.append(
                {
                    "molecule_id": mid,
                    "key": k_str,
                    "smiles": smi_str,
                    "rank": rnk,
                    "score": float(tot_m[ii]),
                    "sp_plus_f": float(sp_f_m[ii]),
                    "prior": float(prior_m[ii]),
                    "formula_key": fki,
                    "formula_rank": int(frank_m[ii]),
                    "promoted": bool(prom[ii]),
                    "is_generated": False,
                    "specialist_prob": float("nan"),
                    "pubchem_only": not _is_annotated_key(k_str, ctx.flags_by_key, mask_truth_keys=mask_tkeys),
                    "source": "index",
                }
            )

        final_rows = known_rows
        if spec.deep_reach and spec_v1 is not None and policy is not None:
            default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
            mode_tag = "twins" if stratum == "Class1_twins" else "noref"
            cond_tag = "B" if stratum in ("Class3A_1hop", "Class3B_cluster") else "A"
            raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
            if raw_novs:
                excl = exclusions[i]
                parent_excl = set(excl)
                if spec.reach_exclude_e180_parents:
                    parent_excl |= ctx.e180_keys
                if stratum == "Class3B_cluster":
                    orig_df = ctx.mol_cands[(ds, mid)]
                    orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys)]
                    del_ranks: set[int] = set()
                    if not orig_b.empty:
                        o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                        o_keys = orig_b["key"].astype(str).to_numpy()[o_idx]
                        for rnk_1, ok in enumerate(o_keys[:15], start=1):
                            if ok in excl:
                                del_ranks.add(rnk_1)
                    surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]
                    filt_novs = BAD.filter_generated_by_parent_exclusion(
                        raw_novs,
                        parent_excl,
                        strict_tier3b=True,
                        deleted_seed_ranks=del_ranks,
                        surviving_top_seed_smiles=surv_smis,
                        fp_cache=ctx._fp_cache,
                    )
                else:
                    filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl)
            else:
                filt_novs = []

            if filt_novs:
                novels: list[dict[str, Any]] = []
                for g in filt_novs:
                    f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    gc = dict(g)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                    novels.append(gc)

                k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
                k_f2_vals = [float(df_m["flare_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))]
                k_g2_vals = [float(df_m["glacier_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))]
                known_ctx = {
                    "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                    "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                    "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                    "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                    **LIR.known_rank_context(k_sp_vals),
                }
                prob_key = (
                    spec.deep_reach_specialist_dir,
                    spec.deep_reach_shift_specialist_dir,
                    float(spec.deep_reach_shift_blend_weight),
                    bool(spec.reach_exclude_e180_parents),
                    ds,
                    mode_tag,
                    cond_tag,
                    mid,
                    len(novels),
                    round(known_ctx["max_known_sp"], 4),
                    round(known_ctx["top1_known_sp"], 4),
                    round(known_ctx["rank2_known_sp"], 4),
                    round(known_ctx["rank3_known_sp"], 4),
                )
                probs = ctx._prob_cache.get(prob_key)
                if probs is None:
                    X1 = LIR.extract_pool_features(novels, known_ctx, schema=spec_v1.feature_schema)
                    probs = spec_v1.predict_proba(X1)
                    if spec_sh is not None:
                        Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
                        w_sh = float(spec.deep_reach_shift_blend_weight)
                        probs = (1.0 - w_sh) * probs + w_sh * spec_sh.predict_proba(Xsh)
                    ctx._prob_cache[prob_key] = probs

                final_rows = LIR.admit_specialist_candidates(known_rows, novels, probs, policy, top_k=BAC.CUT)

        keys_final = [str(r["key"]) for r in final_rows[: BAC.CUT]]
        mrr_val, rnk_hit = _mrr_and_rank(keys_final, tkeys, k=BAC.CUT)
        mrr_out[i] = mrr_val
        if rnk_hit == 1:
            rank1_out[i] = True
        elif rnk_hit is not None:
            rank2_25_out[i] = True
        else:
            absent_out[i] = True

        if emit_ranked_rows:
            for r_pos, rec in enumerate(final_rows[: BAC.CUT], start=1):
                is_gen = bool(rec.get("is_generated", False))
                k_str = str(rec["key"])
                smi_str = str(rec.get("smiles") or "")
                ranked_rows.append(
                    {
                        "molecule_id": bm_id,
                        "rank": r_pos,
                        "key": k_str,
                        "smiles": smi_str if smi_str else SUB.FALLBACK,
                        "score": float(rec.get("score", rec.get("sp_plus_f", 0.0))),
                        "promoted": bool(rec.get("promoted", False)),
                        "is_generated": is_gen,
                        "specialist_prob": float(rec.get("specialist_prob", float("nan"))) if is_gen else float("nan"),
                        "pubchem_only": (False if is_gen else bool(rec.get("pubchem_only", False))),
                        "source": str(rec.get("source", "deep_reach" if is_gen else "index")),
                    }
                )

    out: dict[str, Any] = {
        "mrr": mrr_out,
        "rank1": rank1_out,
        "rank2_25": rank2_25_out,
        "absent": absent_out,
        "promoted": promoted_out,
        "strata": strata_arr,
        "mol_ids_board": mol_ids_board,
        "truth_by_mol_id": truth_by_mol_id,
    }
    if emit_ranked_rows:
        out["ranked_df"] = pd.DataFrame(ranked_rows)
    return out


def solve_simplex_lsq(
    A: np.ndarray,
    b: np.ndarray,
    row_weights: np.ndarray | None = None,
    *,
    c3a_frac_constraint: float | None = None,
    l2_reg: float = 0.0,
    prior_w: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve `min_{w >= 0, sum(w)=1} ||diag(sqrt(rw)) (A w - b)||_2^2 + l2_reg ||w - prior_w||_2^2`."""
    m, k = A.shape
    rw = np.ones(m, dtype=np.float64) if row_weights is None else np.asarray(row_weights, dtype=np.float64)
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
    if c3a_frac_constraint is not None and k == 5:
        # Enforce w[3] / (w[3] + w[4]) == c3a_frac_constraint  <=>  (1-f)*w[3] - f*w[4] == 0
        f = float(c3a_frac_constraint)
        vec = np.array([0.0, 0.0, 0.0, 1.0 - f, -f], dtype=np.float64)
        constraints.append(
            {"type": "eq", "fun": lambda w, v=vec: float(v @ w), "jac": lambda w, v=vec: v}
        )

    bounds = [(0.0, 1.0)] * k
    best_res = None
    starts = [
        pw.copy(),
        np.full(k, 1.0 / k, dtype=np.float64),
        np.array([0.35, 0.20, 0.05, 0.25, 0.15], dtype=np.float64),
        np.array([0.25, 0.30, 0.10, 0.20, 0.15], dtype=np.float64),
    ]
    for w0 in starts:
        res = minimize(
            obj,
            w0,
            jac=jac,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    w = np.clip(best_res.x, 0.0, 1.0)
    w = w / float(np.sum(w))
    pred = A @ w
    resid = pred - b
    return {
        "weights": {s: round(float(v), 6) for s, v in zip(STRATA, w)},
        "weights_vec": w.tolist(),
        "c3_total": round(float(w[3] + w[4]), 6),
        "pred": [round(float(x), 6) for x in pred],
        "target": [round(float(x), 6) for x in b],
        "residual": [round(float(x), 6) for x in resid],
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "max_abs_err": float(np.max(np.abs(resid))),
        "success": bool(best_res.success),
    }


def compute_identifiability_bounds(
    A_3: np.ndarray,
    b_3: np.ndarray,
    mrr_482_vec: np.ndarray,
    target_482: float,
    *,
    tol_rank1: float = 0.005,
    tol_rank2_25: float = 0.032,
    tol_mrr: float = 0.005,
) -> dict[str, dict[str, float]]:
    """Compute exact LP min/max feasible simplex share for each class + C3 total under probe tolerances."""
    # Inequalities: |A_3[0] w - b_3[0]| <= tol_rank1, |A_3[1] w - b_3[1]| <= tol_rank2_25,
    #               |A_3[2] w - b_3[2]| <= tol_rank2_25 + tol_rank1, |mrr_482 @ w - target_482| <= tol_mrr
    k = A_3.shape[1]
    A_ub = np.vstack([
        A_3[0], -A_3[0],
        A_3[1], -A_3[1],
        A_3[2], -A_3[2],
        mrr_482_vec, -mrr_482_vec,
    ])
    b_ub = np.array([
        b_3[0] + tol_rank1, -(b_3[0] - tol_rank1),
        b_3[1] + tol_rank2_25, -(b_3[1] - tol_rank2_25),
        b_3[2] + (tol_rank2_25 + tol_rank1), -(b_3[2] - (tol_rank2_25 + tol_rank1)),
        target_482 + tol_mrr, -(target_482 - tol_mrr),
    ], dtype=np.float64)
    A_eq = np.ones((1, k), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * k

    targets: list[tuple[str, np.ndarray]] = [
        (s, np.eye(k)[i]) for i, s in enumerate(STRATA)
    ] + [
        ("Class3_total", np.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)),
        ("InDB_total", np.array([1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)),
    ]
    out: dict[str, dict[str, float]] = {}
    for name, c in targets:
        r_min = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        r_max = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if r_min.success and r_max.success:
            out[name] = {"min": round(float(r_min.fun), 4), "max": round(float(-r_max.fun), 4)}
        else:
            out[name] = {"min": float("nan"), "max": float("nan")}
    return out


def score_probe_df(
    probe_df: pd.DataFrame,
    truth_by_mol_id: Mapping[str, set[str]],
) -> np.ndarray:
    """Exact MRR@25 vector per molecule of a `submission.apply_class_probe` output DataFrame."""
    mrr = np.zeros(len(probe_df), dtype=np.float64)
    for i, (mid, keys) in enumerate(zip(probe_df["molecule_id"], probe_df["keys"])):
        tkeys = truth_by_mol_id[str(mid)]
        val, _ = _mrr_and_rank(keys, tkeys, k=SUB.MAX_GUESSES)
        mrr[i] = val
    return mrr


def score_slot_subset(
    ranked_df: pd.DataFrame,
    molecules: list[str],
    truth_by_mol_id: Mapping[str, set[str]],
    keep_mask: np.ndarray,
) -> np.ndarray:
    """Exact rank-preserving MRR@25 for an arbitrary boolean slot mask on `ranked_df` (ranks 1..25)."""
    rk = ranked_df.loc[keep_mask]
    by_mol: dict[str, dict[int, str]] = {}
    for mid, rnk, key in zip(rk["molecule_id"], rk["rank"], rk["key"]):
        by_mol.setdefault(str(mid), {})[int(rnk)] = str(key)
    mrr = np.zeros(len(molecules), dtype=np.float64)
    for i, m in enumerate(molecules):
        tkeys = truth_by_mol_id[m]
        slots = by_mol.get(m, {})
        for rnk in sorted(slots):
            if slots[rnk] in tkeys:
                mrr[i] = 1.0 / float(rnk)
                break
    return mrr


def run_calibration(
    *,
    n_boards: int = BAC.DEFAULT_N_BOARDS,
    board_size: int = BAC.DEFAULT_BOARD_SIZE,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nov30 = json.loads(PROBES_NOV30_PATH.read_text(encoding="utf-8"))
    target_rank1 = float(nov30["where_the_answers_are"]["place_1"])
    target_rank2_25 = float(nov30["where_the_answers_are"]["places_2_to_25"])
    target_absent = round(1.0 - target_rank1 - target_rank2_25, 6)

    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    boards = BAC.sample_virtual_boards(manifest_df, n_boards=n_boards, board_size=board_size)
    ctx = BAC.BoardSimContext(manifest_df)
    bdn_cache: dict[str, Any] = {}

    # --- Part A (M6): Per-class (Rank 1, Ranks 2-25, Absent, MRR@25) across 4 historical LB profiles ---
    per_profile_vectors: dict[str, dict[str, Any]] = {}
    m12_board_records: list[dict[str, Any]] = []

    for prof_name, lb_score in HISTORICAL_PROFILES:
        t_p = time.time()
        spec = BAC.profile_spec_from_json(prof_name, historical_lb=lb_score)
        is_492 = prof_name == "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"

        all_mrr: list[np.ndarray] = []
        all_r1: list[np.ndarray] = []
        all_r2: list[np.ndarray] = []
        all_ab: list[np.ndarray] = []
        all_pr: list[np.ndarray] = []
        all_st: list[str] = []

        for b_idx, bdf in enumerate(boards):
            res_b = evaluate_board_detailed(
                ctx,
                bdf,
                spec,
                precomputed_bdn_pairs=bdn_cache,
                emit_ranked_rows=is_492,
            )
            all_mrr.append(res_b["mrr"])
            all_r1.append(res_b["rank1"])
            all_r2.append(res_b["rank2_25"])
            all_ab.append(res_b["absent"])
            all_pr.append(res_b["promoted"])
            all_st.extend(res_b["strata"])
            if is_492:
                m12_board_records.append(res_b)

        mrr_cat = np.concatenate(all_mrr)
        r1_cat = np.concatenate(all_r1)
        r2_cat = np.concatenate(all_r2)
        ab_cat = np.concatenate(all_ab)
        pr_cat = np.concatenate(all_pr)
        st_arr = np.asarray(all_st, dtype=object)

        per_stratum: dict[str, dict[str, float]] = {}
        for s in STRATA:
            mask = st_arr == s
            per_stratum[s] = {
                "n_obs": int(mask.sum()),
                "mrr25": float(np.mean(mrr_cat[mask])),
                "rank1": float(np.mean(r1_cat[mask])),
                "rank2_25": float(np.mean(r2_cat[mask])),
                "absent": float(np.mean(ab_cat[mask])),
                "promoted_rate": float(np.mean(pr_cat[mask])),
            }

        per_profile_vectors[prof_name] = {
            "historical_lb": lb_score,
            "unsupported_knobs": list(spec.unsupported_knobs),
            "default_boardsim_mrr25": float(np.mean(mrr_cat)),
            "default_boardsim_rank1": float(np.mean(r1_cat)),
            "default_boardsim_rank2_25": float(np.mean(r2_cat)),
            "default_boardsim_absent": float(np.mean(ab_cat)),
            "per_stratum": per_stratum,
            "seconds": round(time.time() - t_p, 2),
        }

    # Build M6 linear system matrices
    v482 = per_profile_vectors["wave_d_s4"]["per_stratum"]
    v486 = per_profile_vectors["wave_d_s4_t1a"]["per_stratum"]
    v491 = per_profile_vectors["wave_d_s4_t1a_v2_t1c_reach_v2"]["per_stratum"]
    v492 = per_profile_vectors["wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"]["per_stratum"]

    row_r1 = np.array([v482[s]["rank1"] for s in STRATA], dtype=np.float64)
    row_r2 = np.array([v482[s]["rank2_25"] for s in STRATA], dtype=np.float64)
    row_ab = np.array([v482[s]["absent"] for s in STRATA], dtype=np.float64)
    row_m482 = np.array([v482[s]["mrr25"] for s in STRATA], dtype=np.float64)
    row_m486 = np.array([v486[s]["mrr25"] for s in STRATA], dtype=np.float64)
    row_m491 = np.array([v491[s]["mrr25"] for s in STRATA], dtype=np.float64)
    row_m492 = np.array([v492[s]["mrr25"] for s in STRATA], dtype=np.float64)

    A_probes = np.vstack([row_r1, row_r2, row_ab, row_m482])
    b_probes = np.array([target_rank1, target_rank2_25, target_absent, 0.482], dtype=np.float64)
    c3a_default_frac = float(BAC.STRATUM_QUOTAS_400["Class3A_1hop"]) / float(
        BAC.STRATUM_QUOTAS_400["Class3A_1hop"] + BAC.STRATUM_QUOTAS_400["Class3B_cluster"]
    )
    sol_probes_only = solve_simplex_lsq(
        A_probes,
        b_probes,
        row_weights=np.array([2.0, 1.0, 1.0, 2.0]),
        c3a_frac_constraint=c3a_default_frac,
        prior_w=DEFAULT_SHARES,
    )

    A_joint = np.vstack([row_r1, row_r2, row_ab, row_m482, row_m486, row_m491, row_m492])
    b_joint = np.array([target_rank1, target_rank2_25, target_absent, 0.482, 0.486, 0.491, 0.492], dtype=np.float64)
    # Inverse-variance-inspired weights: Rank 1 & MRR@25 (0.001 rounding) weighted higher than tail-shuffle SE (0.032)
    rw_joint = np.array([2.0, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    sol_joint_free = solve_simplex_lsq(
        A_joint,
        b_joint,
        row_weights=rw_joint,
        prior_w=DEFAULT_SHARES,
    )
    sol_joint_c3ratio = solve_simplex_lsq(
        A_joint,
        b_joint,
        row_weights=rw_joint,
        c3a_frac_constraint=c3a_default_frac,
        prior_w=DEFAULT_SHARES,
    )

    ident_bounds = compute_identifiability_bounds(
        np.vstack([row_r1, row_r2, row_ab]),
        np.array([target_rank1, target_rank2_25, target_absent], dtype=np.float64),
        row_m482,
        0.482,
    )

    m6_result = {
        "schema_version": "w14_t02_m6/v1",
        "created_utc": _utc_now(),
        "targets": {
            "source": "pipeline/results/board_probes/probes_2026-11-30.json",
            "wave_d_s4_rank1": target_rank1,
            "wave_d_s4_rank2_25": target_rank2_25,
            "wave_d_s4_absent": target_absent,
            "historical_lb": {name: lb for name, lb in HISTORICAL_PROFILES},
        },
        "boardsim_default_shares": {s: round(float(v), 6) for s, v in zip(STRATA, DEFAULT_SHARES)},
        "per_profile_vectors": per_profile_vectors,
        "solutions": {
            "probe_only_482": {
                "equations": ["rank1_482", "rank2_25_482", "absent_482", "mrr_482"],
                "c3a_split_fixed_to_default": round(c3a_default_frac, 6),
                **sol_probes_only,
            },
            "joint_probes_and_lb_c3ratio": {
                "equations": ["rank1_482", "rank2_25_482", "absent_482", "mrr_482", "mrr_486", "mrr_491", "mrr_492"],
                "c3a_split_fixed_to_default": round(c3a_default_frac, 6),
                **sol_joint_c3ratio,
            },
            "joint_probes_and_lb_free": {
                "equations": ["rank1_482", "rank2_25_482", "absent_482", "mrr_482", "mrr_486", "mrr_491", "mrr_492"],
                **sol_joint_free,
            },
        },
        "identifiability_bounds": ident_bounds,
    }

    # --- Part B (M12): Exact Additive Partitioning & Expected Probe Readings on 0.492 baseline ---
    probe_names = list(SUB.PROBE_CLASS_ADDITIVE)
    mrr_base_all: list[np.ndarray] = []
    mrr_probes_all: dict[str, list[np.ndarray]] = {p: [] for p in probe_names}
    mrr_comp_prom_slots_all: list[np.ndarray] = []
    mrr_comp_ann_unprom_all: list[np.ndarray] = []
    mrr_comp_prom_mols_all: list[np.ndarray] = []
    mrr_unprom_gen_all: list[np.ndarray] = []
    mrr_unprom_unann_all: list[np.ndarray] = []
    mrr_unprom_ann_all: list[np.ndarray] = []
    strata_492_all: list[str] = []

    max_err_mol_prom_split = 0.0
    max_err_4way_slot_partition = 0.0
    max_err_3way_unprom_partition = 0.0
    n_total_mols_492 = 0

    for res_b in m12_board_records:
        rdf = res_b["ranked_df"]
        mols = res_b["mol_ids_board"]
        tmap = res_b["truth_by_mol_id"]
        base_mrr = res_b["mrr"]
        n_total_mols_492 += len(mols)
        mrr_base_all.append(base_mrr)
        strata_492_all.extend(res_b["strata"])

        # Run all 4 production probes via submission.apply_class_probe
        probe_mrrs: dict[str, np.ndarray] = {}
        for p in probe_names:
            pdf = SUB.apply_class_probe(rdf, mols, p)
            pm = score_probe_df(pdf, tmap)
            probe_mrrs[p] = pm
            mrr_probes_all[p].append(pm)

        # Compute exact complement slot masks on ranks 1..25 for partition identity checks
        is_gen = rdf["is_generated"].to_numpy(dtype=bool)
        is_prom = rdf["promoted"].to_numpy(dtype=bool)
        is_pub = rdf["pubchem_only"].to_numpy(dtype=bool)
        prom_mols = set(rdf.loc[(rdf["rank"] == 1) & is_prom, "molecule_id"].astype(str).tolist())
        in_prom_mol = rdf["molecule_id"].astype(str).isin(prom_mols).to_numpy(dtype=bool)

        mrr_prom_slots = score_slot_subset(rdf, mols, tmap, is_prom)
        mrr_ann_unprom = score_slot_subset(rdf, mols, tmap, (~is_gen) & (~is_prom) & (~is_pub))
        mrr_prom_mols = score_slot_subset(rdf, mols, tmap, in_prom_mol)

        mrr_unprom_gen = score_slot_subset(rdf, mols, tmap, (~in_prom_mol) & is_gen)
        mrr_unprom_unann = score_slot_subset(rdf, mols, tmap, (~in_prom_mol) & (~is_gen) & (~is_prom) & is_pub)
        mrr_unprom_ann = score_slot_subset(rdf, mols, tmap, (~in_prom_mol) & (~is_gen) & (~is_prom) & (~is_pub))

        mrr_comp_prom_slots_all.append(mrr_prom_slots)
        mrr_comp_ann_unprom_all.append(mrr_ann_unprom)
        mrr_comp_prom_mols_all.append(mrr_prom_mols)
        mrr_unprom_gen_all.append(mrr_unprom_gen)
        mrr_unprom_unann_all.append(mrr_unprom_unann)
        mrr_unprom_ann_all.append(mrr_unprom_ann)

        # Identity 1: base == promoted-mols + non-promoted-at-place
        err1 = float(np.max(np.abs(base_mrr - (mrr_prom_mols + probe_mrrs["non-promoted-at-place"]))))
        # Identity 2: base == promoted-slots + generated-at-place + unannotated-db-at-place + annotated-unpromoted-db-at-place
        err2 = float(
            np.max(
                np.abs(
                    base_mrr
                    - (
                        mrr_prom_slots
                        + probe_mrrs["generated-at-place"]
                        + probe_mrrs["unannotated-db-at-place"]
                        + mrr_ann_unprom
                    )
                )
            )
        )
        # Identity 3: non-promoted-at-place == gen(unprom) + unann(unprom) + ann(unprom)
        err3 = float(
            np.max(
                np.abs(
                    probe_mrrs["non-promoted-at-place"]
                    - (mrr_unprom_gen + mrr_unprom_unann + mrr_unprom_ann)
                )
            )
        )
        max_err_mol_prom_split = max(max_err_mol_prom_split, err1)
        max_err_4way_slot_partition = max(max_err_4way_slot_partition, err2)
        max_err_3way_unprom_partition = max(max_err_3way_unprom_partition, err3)

    max_partition_err = max(max_err_mol_prom_split, max_err_4way_slot_partition, max_err_3way_unprom_partition)
    if max_partition_err >= 1e-12:
        raise RuntimeError(f"M12 exact additive partition check FAILED: max_partition_err={max_partition_err:.3e}")

    base_vec = np.concatenate(mrr_base_all)
    st_492 = np.asarray(strata_492_all, dtype=object)
    probe_vecs = {p: np.concatenate(mrr_probes_all[p]) for p in probe_names}
    prom_mols_vec = np.concatenate(mrr_comp_prom_mols_all)
    prom_slots_vec = np.concatenate(mrr_comp_prom_slots_all)
    ann_unprom_vec = np.concatenate(mrr_comp_ann_unprom_all)

    # Per-stratum probe expectation matrix on 0.492 baseline
    per_stratum_probes: dict[str, dict[str, float]] = {}
    for s in STRATA:
        mask = st_492 == s
        per_stratum_probes[s] = {
            "baseline_0492": float(np.mean(base_vec[mask])),
            "generated-at-place": float(np.mean(probe_vecs["generated-at-place"][mask])),
            "generated-only": float(np.mean(probe_vecs["generated-only"][mask])),
            "unannotated-db-at-place": float(np.mean(probe_vecs["unannotated-db-at-place"][mask])),
            "non-promoted-at-place": float(np.mean(probe_vecs["non-promoted-at-place"][mask])),
            "promoted_mol_contrib": float(np.mean(prom_mols_vec[mask])),
            "promoted_slot_contrib": float(np.mean(prom_slots_vec[mask])),
            "annotated_unprom_db_contrib": float(np.mean(ann_unprom_vec[mask])),
        }

    def project_probes(weights_vec: Sequence[float]) -> dict[str, float]:
        w = np.asarray(weights_vec, dtype=np.float64)
        keys_m = [
            "baseline_0492",
            "generated-at-place",
            "generated-only",
            "unannotated-db-at-place",
            "non-promoted-at-place",
            "promoted_mol_contrib",
            "promoted_slot_contrib",
            "annotated_unprom_db_contrib",
        ]
        proj: dict[str, float] = {}
        for km in keys_m:
            v = np.array([per_stratum_probes[s][km] for s in STRATA], dtype=np.float64)
            proj[km] = round(float(w @ v), 6)
        proj["exact_class1_contrib_via_diff"] = round(proj["baseline_0492"] - proj["non-promoted-at-place"], 6)
        return proj

    m12_result = {
        "schema_version": "w14_t02_m12/v1",
        "created_utc": _utc_now(),
        "baseline_profile": "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb",
        "n_boards": n_boards,
        "board_size": board_size,
        "n_obs": n_total_mols_492,
        "partition_verification": {
            "max_err_mol_prom_split": max_err_mol_prom_split,
            "max_err_4way_slot_partition": max_err_4way_slot_partition,
            "max_err_3way_unprom_partition": max_err_3way_unprom_partition,
            "max_partition_err": max_partition_err,
            "passed_lt_1e12": bool(max_partition_err < 1e-12),
        },
        "per_stratum_probes": per_stratum_probes,
        "expected_probe_readings": {
            "under_boardsim_default_shares": project_probes(DEFAULT_SHARES),
            "under_m6_joint_c3ratio_shares": project_probes(sol_joint_c3ratio["weights_vec"]),
            "under_m6_probe_only_482_shares": project_probes(sol_probes_only["weights_vec"]),
        },
    }

    (out_dir / "m6_class_shares.json").write_text(json.dumps(m6_result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "m12_probe_calibration.json").write_text(json.dumps(m12_result, indent=2) + "\n", encoding="utf-8")

    elapsed = round(time.time() - t0, 2)
    return {"m6": m6_result, "m12": m12_result, "elapsed_s": elapsed}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 14 T02 M6 algebraic class-share solver & M12 probe calibration.")
    ap.add_argument("--n-boards", type=int, default=BAC.DEFAULT_N_BOARDS)
    ap.add_argument("--board-size", type=int, default=BAC.DEFAULT_BOARD_SIZE)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)

    res = run_calibration(n_boards=a.n_boards, board_size=a.board_size, out_dir=a.out_dir)
    m6 = res["m6"]
    m12 = res["m12"]
    print(f"=== M6 Algebraic Class-Share Solver ({res['elapsed_s']} s) ===")
    for name, sol in m6["solutions"].items():
        print(f"  {name}: {sol['weights']} (C3_total={sol['c3_total']:.4f}, rmse={sol['rmse']:.5f}, max_err={sol['max_abs_err']:.5f})")
    print(f"=== M12 Additive Partition Check ===")
    print(f"  max_partition_err = {m12['partition_verification']['max_partition_err']:.3e} (PASS={m12['partition_verification']['passed_lt_1e12']})")
    print("  Expected 0.492 probe readings (under M6 joint shares):")
    for k, v in m12["expected_probe_readings"]["under_m6_joint_c3ratio_shares"].items():
        print(f"    {k}: {v:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
