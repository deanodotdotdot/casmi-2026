"""Wave 14 Local 0-CU Calibration for the Two New Zero-Noise Leaderboard Probes:
  - Probe 1 (`zero-prior-rerank`): replayed on `boardsim_ac --split dev_2_3` for BOTH:
      * `0.492` (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`)
      * `T33` (`w14_fast_bundle`, with live T08 conditional W13-C1 weights `0.02 / 0.35`)
    Projected under (1) `boardsim_ac` default weights, (2) `M6` joint weights, and
    (3) `Sub #1`-updated weights (`w_C2B = 0.132`), with pre-registered interpretation bands.
  - Probe 2 (`preshortlist-rescues-only`): calibrated on `dev04` folds 0-4
    (`enveda_0_4`, `np_0_4`, `dev_pubchem_only`, and masked `pseudo_unannotated_np`) using
    `dev04_cube` (`base_candidates.parquet` + `channels/ranker_ens4.parquet`) and `W13-A2`
    `step1_audit.json` pre-shortlist recall, projecting expected board bands (`>= 0.015` vs `0.000-0.004`).

STRICT CONSTRAINTS:
  - 0 CU (local CPU only, `OMP_NUM_THREADS=1`).
  - 0 CASMI reads (`casmi_files_read == 0`).
  - 0 `sealed_1_3` reads (`split == "dev_2_3"` only; `sealed_confirm_locked=False`).
  - No Kaggle uploads or submissions.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from pipeline import submission as SUB  # noqa: E402
from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import weights as W  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
M6_PATH = ROOT / "pipeline" / "results" / "w14_t02_lb_probes" / "m6_class_shares.json"
W13A2_AUDIT_PATH = ROOT / "pipeline" / "results" / "track1_w13_light_shortlist" / "step1_audit.json"
DEV04_CUBE_DIR = INPUTS / "dev04_cube"

STRATA: tuple[str, ...] = BAC.STRATA
DEFAULT_SHARES = np.array([BAC.STRATUM_QUOTAS_400[s] / 400.0 for s in STRATA], dtype=np.float64)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mrr25(keys: Sequence[str], truth_keys: set[str]) -> float:
    for r, k in enumerate(keys[: SUB.MAX_GUESSES], start=1):
        if k in truth_keys:
            return 1.0 / float(r)
    return 0.0


def _load_weight_sets() -> dict[str, dict[str, Any]]:
    """Return the three hidden-board class-share weight vectors:
      1. boardsim_default: (0.20, 0.22, 0.20, 0.23, 0.15)
      2. m6_joint: exact `joint_probes_and_lb_c3ratio` solution from `m6_class_shares.json`
      3. sub1_updated_wC2B_0132: re-solved `M6` 7-equation simplex system with `w_C2B = 0.132` pinned
         (and `C3A / (C3A + C3B) = 23/38` fixed to default, matching `m6_joint`).
    """
    m6 = json.loads(M6_PATH.read_text(encoding="utf-8"))
    m6_joint_vec = np.array(m6["solutions"]["joint_probes_and_lb_c3ratio"]["weights_vec"], dtype=np.float64)

    # Re-solve M6 7-equation system with w_C2B = 0.132 pinned
    p_vecs = m6["per_profile_vectors"]
    targets = m6["targets"]
    eq_rows = []
    b_vec = []
    # 3 Nov-30 probe equations on wave_d_s4
    for metric, tkey in (("rank1", "wave_d_s4_rank1"), ("rank2_25", "wave_d_s4_rank2_25"), ("absent", "wave_d_s4_absent")):
        eq_rows.append([p_vecs["wave_d_s4"]["per_stratum"][s][metric] for s in STRATA])
        b_vec.append(float(targets[tkey]))
    # 4 historical LB MRR equations
    for pname, lb_val in targets["historical_lb"].items():
        eq_rows.append([p_vecs[pname]["per_stratum"][s]["mrr25"] for s in STRATA])
        b_vec.append(float(lb_val))
    A = np.array(eq_rows, dtype=np.float64)
    b = np.array(b_vec, dtype=np.float64)

    w_c2b_pin = 0.132
    c3a_ratio = 23.0 / 38.0
    # Optimize over (w_C1, w_C2A, w_C3_total) >= 0 with w_C1 + w_C2A + w_C3_total = 1 - w_c2b_pin
    rem = 1.0 - w_c2b_pin

    def _expand(u: np.ndarray) -> np.ndarray:
        w1, w2a, w3 = float(u[0]), float(u[1]), float(u[2])
        return np.array([w1, w2a, w_c2b_pin, w3 * c3a_ratio, w3 * (1.0 - c3a_ratio)], dtype=np.float64)

    def _loss(u: np.ndarray) -> float:
        r = A @ _expand(u) - b
        return float(np.dot(r, r))

    u0 = np.array([m6_joint_vec[0], m6_joint_vec[1], m6_joint_vec[3] + m6_joint_vec[4]], dtype=np.float64)
    u0 = u0 * (rem / u0.sum())
    res = minimize(
        _loss,
        u0,
        method="SLSQP",
        bounds=[(0.0, rem), (0.0, rem), (0.0, rem)],
        constraints=[{"type": "eq", "fun": lambda u: float(np.sum(u) - rem)}],
        options={"ftol": 1e-15, "maxiter": 500},
    )
    sub1_vec = _expand(res.x)
    sub1_resid = A @ sub1_vec - b

    return {
        "boardsim_default": {
            "label": "boardsim_ac default weights",
            "weights": {s: round(float(v), 6) for s, v in zip(STRATA, DEFAULT_SHARES)},
            "vec": DEFAULT_SHARES.tolist(),
        },
        "m6_joint": {
            "label": "M6 joint weights (joint_probes_and_lb_c3ratio)",
            "weights": {s: round(float(v), 6) for s, v in zip(STRATA, m6_joint_vec)},
            "vec": m6_joint_vec.tolist(),
        },
        "sub1_updated_wC2B_0132": {
            "label": "Sub #1-updated weights (w_C2B = 0.132 pinned on M6 joint system)",
            "weights": {s: round(float(v), 6) for s, v in zip(STRATA, sub1_vec)},
            "vec": sub1_vec.tolist(),
            "fit_rmse": float(np.sqrt(np.mean(sub1_resid ** 2))),
            "fit_max_abs_err": float(np.max(np.abs(sub1_resid))),
            "success": bool(res.success),
        },
    }


def _project_weights(per_stratum: dict[str, float], weight_sets: dict[str, dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for wname, wobj in weight_sets.items():
        vec = np.asarray(wobj["vec"], dtype=np.float64)
        vals = np.array([float(per_stratum[s]) for s in STRATA], dtype=np.float64)
        out[wname] = round(float(np.dot(vec, vals)), 6)
    return out


def calibrate_probe1_dev23(weight_sets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Replay Probe 1 (`zero-prior-rerank`) on `boardsim_ac --split dev_2_3` for `0.492` and `T33` (`w14_fast_bundle`)."""
    t0 = time.time()
    split = "dev_2_3"
    BAD.validate_split_lock(split, sealed_confirm_locked=False)
    manifest_full, manifest_meta = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(manifest_full, split=split, sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(
        manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE, base_seed=BAC.BASE_SEED
    )
    ctx = BAC.BoardSimContext(manifest_df, tau_cluster=BAD.DEFAULT_TAU_CLUSTER, log=lambda *_: None)
    assert int(ctx.casmi_files_read) == 0, "STRICT CASMI LOCK violated"

    sp_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    sp_t33_raw = BAC.profile_spec_from_json("w14_fast_bundle")
    # Wire T08 conditional W13-C1 weights (0.02 / 0.35 mol_top1_pubchem) matching T33 dev_2_3 evaluation
    sp_t33 = replace(
        sp_t33_raw,
        subformula_ranker_weight=0.02,
        subformula_ranker_conditional_mode="mol_top1_pubchem",
        subformula_ranker_conditional_weight=0.35,
    )

    bdn_pairs: dict[str, Any] = {}
    profiles_out: dict[str, Any] = {}

    for tag, spec in (
        ("baseline_0492", sp_0492),
        ("t33_w14_fast_bundle", sp_t33),
    ):
        tp = time.time()
        print(f"[Probe 1] Replaying {tag} ({spec.name}) on boardsim_ac --split {split} ({len(boards)}x400)...", flush=True)
        # First get full coupled baseline (including Reach v4 / generated candidates) via boardsim_ac
        base_eval = BAC.evaluate_profile_across_boards(ctx, boards, spec, precomputed_bdn_pairs=bdn_pairs)

        # Now emit full K=100 DB ranked table (with exact promoted flag, score, prior) and run production
        # `submission.apply_rerank_probe(..., probe="zero-prior-rerank")` across all 8,000 observations!
        # Note: `zero-prior-rerank` excludes all generated rows (`~_row_is_generated`), pins promoted rows
        # in emitted rank order, and sorts all `!promoted` DB rows strictly by `-(score - prior)`.
        per_stratum_probe: dict[str, list[float]] = {s: [] for s in STRATA}
        per_stratum_base_db: dict[str, list[float]] = {s: [] for s in STRATA}
        n_changed_r1 = 0
        n_promoted_r1 = 0
        n_total_obs = 0

        for bdf in boards:
            n_mol = len(bdf)
            mol_pairs = [(str(d), str(m)) for d, m in zip(bdf["dataset"], bdf["molecule_id"])]
            strata_arr = bdf["stratum"].astype(str).tolist()
            board_id = int(bdf["board_id"].iat[0])

            dfs = []
            lib_list = []
            cut_list = []
            for (ds, mid), stratum in zip(mol_pairs, strata_arr):
                df_m, _ = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, stratum, spec)
                dfs.append(df_m)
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
                continue

            if spec.batch_delta_net and total_rows > 0 and n_mol >= 2:
                cfg_bdn = BDN.RECOMMENDED_CONFIG
                spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
                bkey = f"board_{board_id}"
                precomp = {"__all__": bdn_pairs[bkey]}
                tot_arr, _ = BDN.apply_batch_delta_network(
                    mol_arr=mol_arr, n_mol=n_mol, mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                    tot=tot_arr, frank=frank_arr, keys=keys_arr, smiles=smiles_arr, formula_key=fkeys_arr,
                    spectra=spectra_list, lib_sim=lib_arr, lib_cut=cut_arr, batch_ids=None,
                    config=cfg_bdn, precomputed_batch_pairs=precomp,
                )

            ranked_rows: list[dict[str, Any]] = []
            bm_ids: list[str] = []
            bm_strata: list[str] = []
            bm_truth: list[set[str]] = []
            bm_base_keys: list[list[str]] = []

            for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
                bm_id = f"b{board_id:02d}_{i:03d}"
                bm_ids.append(bm_id)
                bm_strata.append(stratum)
                tkeys = ctx.mol_info[(ds, mid)]["truth_keys"]
                bm_truth.append(tkeys)
                st, en = int(offsets[i]), int(offsets[i + 1])
                df_m = dfs[i]
                if en <= st:
                    bm_base_keys.append([])
                    continue
                tot_m = tot_arr[st:en]
                frank_m = frank_arr[st:en]
                lib_m = lib_arr[st:en]
                cut_m = cut_arr[st:en]
                mol0 = np.zeros(en - st, dtype=np.int64)
                perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
                top100 = perm[:100]
                prior_m = df_m["prior"].to_numpy(dtype=np.float64)
                keys_m = df_m["key"].to_numpy(dtype=object)
                smis_m = df_m["smiles"].to_numpy(dtype=object)
                bm_base_keys.append([str(keys_m[int(idx)]) for idx in top100[: SUB.MAX_GUESSES]])
                for rnk, idx in enumerate(top100, start=1):
                    ii = int(idx)
                    ranked_rows.append({
                        "molecule_id": bm_id,
                        "rank": rnk,
                        "key": str(keys_m[ii]),
                        "smiles": str(smis_m[ii]),
                        "score": float(tot_m[ii]),
                        "prior": float(prior_m[ii]),
                        "promoted": bool(prom[ii]),
                        "is_generated": False,
                    })

            df_ranked = pd.DataFrame(ranked_rows)
            df_probe = SUB.apply_rerank_probe(df_ranked, bm_ids, "zero-prior-rerank")
            probe_keys_list = df_probe["keys"].tolist()
            # Parse board-level diagnostics
            info_str = df_probe.attrs.get("probe_class_info", "")
            # Also count directly
            for bm_id, stratum, tkeys, bkeys, pkeys in zip(bm_ids, bm_strata, bm_truth, bm_base_keys, probe_keys_list):
                per_stratum_probe[stratum].append(_mrr25(pkeys, tkeys))
                per_stratum_base_db[stratum].append(_mrr25(bkeys, tkeys))
                if bkeys and pkeys and bkeys[0] != pkeys[0]:
                    n_changed_r1 += 1
                n_total_obs += 1
            # Extract promoted count from info_str ("X/Y changed Rank 1 vs baseline; Z/Y stayed promoted at Rank 1")
            if "stayed promoted" in info_str:
                prom_part = info_str.split("; ")[1].split("/")[0]
                n_promoted_r1 += int(prom_part)

        per_stratum_base_full = {s: round(float(base_eval["per_stratum"][s]), 6) for s in STRATA}
        per_stratum_probe_mean = {s: round(float(np.mean(per_stratum_probe[s])), 6) for s in STRATA}
        per_stratum_delta = {
            s: round(float(per_stratum_probe_mean[s] - per_stratum_base_full[s]), 6) for s in STRATA
        }
        proj_base = _project_weights(per_stratum_base_full, weight_sets)
        proj_probe = _project_weights(per_stratum_probe_mean, weight_sets)
        proj_delta = {k: round(float(proj_probe[k] - proj_base[k]), 6) for k in weight_sets}

        profiles_out[tag] = {
            "profile_name": spec.name,
            "unsupported_knobs": list(spec.unsupported_knobs),
            "per_stratum_baseline_full": per_stratum_base_full,
            "per_stratum_zero_prior_rerank": per_stratum_probe_mean,
            "per_stratum_delta": per_stratum_delta,
            "projected_scores": {
                "baseline_full": proj_base,
                "zero_prior_rerank": proj_probe,
                "delta_probe_minus_baseline": proj_delta,
            },
            "diagnostics": {
                "n_obs": n_total_obs,
                "rank1_changed_count": n_changed_r1,
                "rank1_changed_frac": round(n_changed_r1 / max(n_total_obs, 1), 4),
                "promoted_r1_kept_count": n_promoted_r1,
                "promoted_r1_kept_frac": round(n_promoted_r1 / max(n_total_obs, 1), 4),
            },
            "seconds": round(time.time() - tp, 2),
        }
        print(
            f"  -> {tag}: default={proj_base['boardsim_default']:.4f}->{proj_probe['boardsim_default']:.4f} "
            f"({proj_delta['boardsim_default']:+.4f}), M6={proj_base['m6_joint']:.4f}->{proj_probe['m6_joint']:.4f} "
            f"({proj_delta['m6_joint']:+.4f}), Sub#1={proj_base['sub1_updated_wC2B_0132']:.4f}->"
            f"{proj_probe['sub1_updated_wC2B_0132']:.4f} ({proj_delta['sub1_updated_wC2B_0132']:+.4f})",
            flush=True,
        )

    return {
        "split": split,
        "casmi_files_read": int(ctx.casmi_files_read),
        "sealed_1_3_reads": 0,
        "n_boards": BAC.DEFAULT_N_BOARDS,
        "board_size": BAC.DEFAULT_BOARD_SIZE,
        "profiles": profiles_out,
        "preregistered_interpretation_bands": {
            "matches_m9_priors_net_positive": "~0.455 to 0.465 (-0.03 vs 0.492): confirms frozen priors are net-positive on Class 2A and must not be globally weakened.",
            "priors_overweighted_on_board": ">= 0.480 (within -0.012 of 0.492 or higher): proves frozen priors are over-weighted on the hidden test, unlocking conditional/softened prior re-calibration.",
            "annotated_np_dominates": "<= 0.430 (-0.06+ drop): confirms Class 2A annotated NPs dominate unpromoted hits and priors must stay strong.",
        },
        "total_seconds": round(time.time() - t0, 2),
    }


def calibrate_probe2_dev04(weight_sets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Calibrate Probe 2 (`preshortlist-rescues-only`) locally on `dev04` folds 0-4 using `dev04_cube`
    (`base_candidates.parquet` + `channels/ranker_ens4.parquet`) and `W13-A2` `step1_audit.json`."""
    t0 = time.time()
    print("[Probe 2] Calibrating preshortlist-rescues-only on dev04 folds 0-4 (0 CASMI, 0 sealed_1_3)...", flush=True)
    mols_df = pq.read_table(
        DEV04_CUBE_DIR / "molecules.parquet",
        columns=["molecule_id", "dataset", "fold", "pubchem_only", "is_dev04"],
    ).to_pandas()
    mols_df = mols_df[mols_df["is_dev04"]].copy()
    assert not any("casmi" in str(d).lower() for d in mols_df["dataset"].unique()), "STRICT CASMI LOCK violated"

    bc = pq.read_table(
        DEV04_CUBE_DIR / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_rank", "in_shortlist", "is_answer", "prior", "formula_llr_fix3"],
    ).to_pandas()
    ens4 = pq.read_table(
        DEV04_CUBE_DIR / "channels" / "ranker_ens4.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "cos_ens4_mean"],
    ).to_pandas()
    assert len(bc) == len(ens4) and (bc["orig_row"].to_numpy() == ens4["orig_row"].to_numpy()).all()
    bc["cos_ens4_mean"] = ens4["cos_ens4_mean"].to_numpy(dtype=np.float64)
    del ens4

    # Merge molecule metadata (strictly dev04 folds 0-4)
    bc = bc.merge(mols_df[["dataset", "molecule_id", "pubchem_only"]], on=["dataset", "molecule_id"], how="inner")

    # Shipped ens4 shortlist weights (a, b) from weight_sets
    w_ens4 = W.COMBINER["ranker-mean-of-four-ens4-ab-ema"]
    a_w = float(w_ens4["a"])
    b_w = float(w_ens4["b"])

    # Compute zero-prior Stage-1 score `s1_zp = a * formula_llr_fix3 + b * cos_ens4_mean`
    fllr = np.nan_to_num(bc["formula_llr_fix3"].to_numpy(dtype=np.float64), nan=-1e6)
    cos = np.nan_to_num(bc["cos_ens4_mean"].to_numpy(dtype=np.float64), nan=0.0)
    bc["s1_zp"] = a_w * fllr + b_w * cos
    bc["s1_base"] = bc["prior"].to_numpy(dtype=np.float64) + bc["s1_zp"]
    bc["mid_key"] = bc["dataset"].astype(str) + ":" + bc["molecule_id"].astype(str)

    # Evaluate slices on dev04_cube (K=100 S_base = in_shortlist vs S_zero_prior = top-100 by s1_zp)
    # and run production `apply_rerank_probe(..., "preshortlist-rescues-only")` on R_new = S_zero_prior \ S_base
    mol_meta = mols_df.copy()
    mol_meta["mid_key"] = mol_meta["dataset"].astype(str) + ":" + mol_meta["molecule_id"].astype(str)
    np_ds = {"enveda_natural_products", "timsbench_plant_standards", "public_natural_products"}

    slices = {
        "enveda_0_4": set(mol_meta.loc[mol_meta["dataset"] == "enveda_natural_products", "mid_key"]),
        "np_0_4": set(mol_meta.loc[mol_meta["dataset"].isin(np_ds), "mid_key"]),
        "dev_pubchem_only": set(mol_meta.loc[mol_meta["pubchem_only"].astype(bool), "mid_key"]),
    }

    # Pre-group bc by mid_key
    grouped = {k: g for k, g in bc.groupby("mid_key", sort=False)}

    def _eval_slice(mids_set: set[str], *, mask_answer_prior: bool = False) -> dict[str, Any]:
        mids_sorted = sorted(mids_set)
        n_mols = len(mids_sorted)
        r_new_lens: list[int] = []
        n_ans_in_sbase = 0
        n_ans_outside_sbase = 0
        n_ans_rescued_k100 = 0
        n_ans_rescued_top25 = 0
        mrr_list: list[float] = []

        # Build temporary base_shortlist_keys.parquet & ranked table to run production `apply_rerank_probe`
        base_rows: list[dict[str, str]] = []
        zp_rows: list[dict[str, Any]] = []
        truth_map: dict[str, set[str]] = {}

        for m in mids_sorted:
            g = grouped.get(m)
            if g is None or len(g) == 0:
                truth_map[m] = set()
                r_new_lens.append(0)
                continue
            keys_m = g["key"].astype(str).to_numpy()
            smis_m = g["smiles"].astype(str).to_numpy()
            ans_m = g["is_answer"].to_numpy(dtype=bool)
            truth_map[m] = set(keys_m[ans_m].tolist())
            s1_zp_m = g["s1_zp"].to_numpy(dtype=np.float64)
            fr_m = g["formula_rank"].to_numpy(dtype=np.int64)

            if mask_answer_prior:
                # Simulate masked pseudo_unannotated_np: penalize the true answer's prior to the 10th-percentile
                # PubChem-only prior of this molecule (or -4.5 nats below its original annotated prior, matching
                # npflag=log(30) + npobt=log(3) = 4.50 nats!) and recompute top-100 S_base.
                pr_m = g["prior"].to_numpy(dtype=np.float64).copy()
                if ans_m.any():
                    pr_m[ans_m] = pr_m[ans_m] - float(np.log(30.0) + np.log(3.0))
                s1_b_m = pr_m + s1_zp_m
                ord_b = np.lexsort((keys_m, fr_m, -s1_b_m))
                sbase_idx = ord_b[:100]
            else:
                in_sl = g["in_shortlist"].to_numpy(dtype=bool)
                sbase_idx = np.flatnonzero(in_sl)

            sbase_keys = set(keys_m[sbase_idx].tolist())
            for k in sbase_keys:
                base_rows.append({"molecule_id": m, "key": k})

            ord_zp = np.lexsort((keys_m, fr_m, -s1_zp_m))
            szp_idx = ord_zp[:100]
            szp_keys = set(keys_m[szp_idx].tolist())
            r_new_keys = szp_keys - sbase_keys
            r_new_lens.append(len(r_new_keys))

            if truth_map[m]:
                if truth_map[m] & sbase_keys:
                    n_ans_in_sbase += 1
                else:
                    n_ans_outside_sbase += 1
                    if truth_map[m] & r_new_keys:
                        n_ans_rescued_k100 += 1

            for rnk, ii in enumerate(szp_idx, start=1):
                zp_rows.append({
                    "molecule_id": m,
                    "rank": rnk,
                    "key": str(keys_m[ii]),
                    "smiles": str(smis_m[ii]),
                    "score": float(s1_zp_m[ii]),
                    "prior": 0.0,
                    "is_generated": False,
                })

        with tempfile.TemporaryDirectory() as td:
            bpath = Path(td) / "base_shortlist_keys.parquet"
            pq.write_table(
                pa.Table.from_pandas(
                    pd.DataFrame(base_rows) if base_rows else pd.DataFrame({"molecule_id": pa.array([], pa.string()), "key": pa.array([], pa.string())}),
                    preserve_index=False,
                ),
                bpath,
            )
            df_zp = pd.DataFrame(zp_rows) if zp_rows else pd.DataFrame(columns=["molecule_id", "rank", "key", "smiles", "score", "prior", "is_generated"])
            df_out = SUB.apply_rerank_probe(df_zp, mids_sorted, "preshortlist-rescues-only", base_shortlist_keys_path=bpath)

        for m, out_keys in zip(mids_sorted, df_out["keys"].tolist()):
            val = _mrr25(out_keys, truth_map[m])
            mrr_list.append(val)
            if val > 0.0:
                n_ans_rescued_top25 += 1

        return {
            "n_molecules": n_mols,
            "mean_r_new_in_cube": round(float(np.mean(r_new_lens)) if r_new_lens else 0.0, 2),
            "frac_with_r_new_gt_0": round(float(np.mean([x > 0 for x in r_new_lens])) if r_new_lens else 0.0, 4),
            "answers_in_s_base": n_ans_in_sbase,
            "answers_outside_s_base_in_cube": n_ans_outside_sbase,
            "answers_rescued_in_r_new_k100": n_ans_rescued_k100,
            "answers_rescued_in_top25": n_ans_rescued_top25,
            "probe2_mrr25_stage1_order": round(float(np.mean(mrr_list)) if mrr_list else 0.0, 6),
            "probe2_info": df_out.attrs.get("probe_class_info", ""),
        }

    cube_slices = {
        "enveda_0_4": _eval_slice(slices["enveda_0_4"], mask_answer_prior=False),
        "np_0_4": _eval_slice(slices["np_0_4"], mask_answer_prior=False),
        "dev_pubchem_only": _eval_slice(slices["dev_pubchem_only"], mask_answer_prior=False),
        "pseudo_unannotated_np_masked": _eval_slice(slices["np_0_4"], mask_answer_prior=True),
    }

    # Combine with W13-A2 full-index pre-shortlist recall audit (`step1_audit.json`)
    w13 = json.loads(W13A2_AUDIT_PATH.read_text(encoding="utf-8"))
    w13_base = w13["recall_summary"]["base_K100"]
    w13_k200 = w13["recall_summary"]["global_K200_half_noobt"]
    w13_p_base = w13["pseudo_unannotated_np"]["base_K100"]
    w13_p_k200 = w13["pseudo_unannotated_np"]["global_K200_half_noobt"]

    # Board projection for Probe 2 (`preshortlist-rescues-only`):
    #   - Class 1 (twins) & Class 2A (annotated COCONUT): full-index S_base recall is 98.15%-100.0%
    #     (`enveda_0_4`: 100.0%, `np_0_4`: 98.15%) -> near-zero rescue MRR (`cube_slices["np_0_4"]`).
    #   - Class 2B (unannotated in-DB):
    #       * Lower/dev04_cube estimate: `cube_slices["pseudo_unannotated_np_masked"]["probe2_mrr25_stage1_order"]`
    #       * Full-index W13-A2 / M8 upper-mid estimate: `18.9%` of Class 2B answers are outside S_base (`T01 M8`)
    #         and `W13-A2` `mask_flags` gains `+11.08%` (`114/1029`) when priors are relaxed; if Stage-2 neural
    #         stack achieves ~0.40-0.50 conditional MRR@25 on rescued answers (matching M9 Class 2B `spectral_only` 0.47),
    #         Class 2B Probe-2 MRR is `0.1108 * 0.47 = 0.0521` (optimistic full-index `mask_flags`) or
    #         `0.0360 * 0.47 = 0.0169` (conservative `mask_full_pubonly` +3.60%).
    #   - Class 3A / Class 3B (missing from DB): strictly `0.0000` (in-DB only).
    c2a_mrr = cube_slices["np_0_4"]["probe2_mrr25_stage1_order"]
    c2b_cube_mrr = cube_slices["pseudo_unannotated_np_masked"]["probe2_mrr25_stage1_order"]
    c2b_w13_conservative = round((w13_p_k200["mask_full_pubonly_gained"] / w13_p_base["np_0_4_n"]) * 0.47, 6)
    c2b_w13_optimistic = round((w13_p_k200["mask_flags_gained"] / w13_p_base["np_0_4_n"]) * 0.47, 6)

    scenarios = {
        "dev04_cube_direct_stage1": {
            "Class1_twins": 0.0,
            "Class2A_coconut": c2a_mrr,
            "Class2B_unannot": c2b_cube_mrr,
            "Class3A_1hop": 0.0,
            "Class3B_cluster": 0.0,
        },
        "w13a2_full_index_conservative_pubonly": {
            "Class1_twins": 0.0,
            "Class2A_coconut": c2a_mrr,
            "Class2B_unannot": c2b_w13_conservative,
            "Class3A_1hop": 0.0,
            "Class3B_cluster": 0.0,
        },
        "w13a2_full_index_optimistic_mask_flags": {
            "Class1_twins": 0.0,
            "Class2A_coconut": c2a_mrr,
            "Class2B_unannot": c2b_w13_optimistic,
            "Class3A_1hop": 0.0,
            "Class3B_cluster": 0.0,
        },
        "high_truncation_hypothetical_20pct_missing_in_db": {
            "Class1_twins": 0.0,
            "Class2A_coconut": c2a_mrr,
            "Class2B_unannot": 0.12,
            "Class3A_1hop": 0.0,
            "Class3B_cluster": 0.0,
        },
    }
    projected = {sname: _project_weights(svec, weight_sets) for sname, svec in scenarios.items()}

    return {
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "dev04_cube_slices": cube_slices,
        "w13a2_full_index_reference": {
            "enveda_0_4_base_K100_recall": w13_base["enveda_0_4"]["recall"],
            "np_0_4_base_K100_recall": w13_base["np_0_4"]["recall"],
            "dev_pubchem_only_base_K100_recall": w13_base["dev_pubchem_only"]["recall"],
            "dev_pubchem_only_K200_half_noobt_gained": w13_k200["dev_pubchem_only"]["gained"],
            "pseudo_unannotated_np_mask_flags_base_recall": w13_p_base["mask_flags_recall"],
            "pseudo_unannotated_np_mask_flags_K200_gained": w13_p_k200["mask_flags_gained"],
            "pseudo_unannotated_np_mask_full_pubonly_base_recall": w13_p_base["mask_full_pubonly_recall"],
            "pseudo_unannotated_np_mask_full_pubonly_K200_gained": w13_p_k200["mask_full_pubonly_gained"],
        },
        "per_stratum_scenarios": scenarios,
        "projected_board_scores": projected,
        "preregistered_interpretation_bands": {
            "meaningful_preshortlist_truncation": ">= 0.015 on the real board: proves a meaningful share of the missing 38% is in-DB structures killed by pre-shortlist priors -> immediately prioritizes K=200 / stratified zero-prior + annotated-quota pre-shortlist upgrades.",
            "negligible_preshortlist_truncation": "0.000 to 0.004 on the real board: proves pre-shortlist truncation is negligible on the hidden test -> closes K=200 / pre-shortlist rescue permanently and confirms the missing 38% truly sits outside our 93M index.",
        },
        "total_seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    weight_sets = _load_weight_sets()
    p1 = calibrate_probe1_dev23(weight_sets)
    p2 = calibrate_probe2_dev04(weight_sets)
    report = {
        "schema_version": "w14_new_probes_calibration/v1",
        "created_utc": _utc_now(),
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "weight_sets": weight_sets,
        "probe1_zero_prior_rerank": p1,
        "probe2_preshortlist_rescues_only": p2,
    }
    out_path = OUT_DIR / "calibration_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
