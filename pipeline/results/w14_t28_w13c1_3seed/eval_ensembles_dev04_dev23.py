"""Fast 0-CU evaluation of 1-seed, 2-seed, and 3-seed W13-C1 ensembles from pre-scored T07 parquets.

Evaluates on:
  1. Strict `is_dev04` standalone Top-1 and MRR@25 (`enveda_0_4`, `timsbench`, `np_0_4`, `gnps_0_4`, `all_dev04`),
     plus per-checkpoint spread-ratio calibration audit (`AGENTS.md` >1.25x rule).
  2. Stacked `dev04_cube` (`wave_d_s4_t1a_v2_t1c` + ensemble blend via `apply_t1a_v2_t1c(ds, ctx)` and
     exact `cand["in_shortlist"]` shortlist mask, `stdR == 1.0`, `0%` prior shrinkage):
     - Uniform `w=0.020` (and Round 6 `#75` kill check on `ev-70f7877841ae4d90` at `w in {0.015, 0.020, 0.025, 0.030}`)
     - T08 `mol_top1_pubchem` (`w_base=0.020, w_pub=0.35`, `h1_frac=0.25`)
  3. `boardsim_ac --split dev_2_3` (`20 x 400`, `BAC.compare_profiles(cand, base)`, `0` `sealed_1_3` reads, `0` CASMI reads).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import cube_hooks as CH  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import combiner  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import (  # noqa: E402
    DEFAULT_H1_FRAC,
    apply_conditional_variance_locked_blend,
)
from pipeline.subformula_ranker.ensemble_scorer import (  # noqa: E402
    calibrate_and_average_ensemble_scores,
)

CAND_FLAGS_PQ: Path = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"
CUBE_CHANNELS: tuple[str, ...] = (
    "ranker_ens4",
    "glacier_v2",
    "iceberg_backfill",
    "flare_v1_v2",
    "lib_t1a",
)
MODES: tuple[str, ...] = ("nolib", "noref", "twins")
SLICES: tuple[str, ...] = (
    "enveda_0_4",
    "timsbench",
    "np_0_4",
    "np_cho",
    "gnps_0_4",
    "dev_pubchem_only",
    "dev_0_4",
)
KILL_CHECK_MOLECULE_ID: str = "ev-70f7877841ae4d90"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_annotated_keys() -> set[str]:
    df = pq.read_table(CAND_FLAGS_PQ).to_pandas()
    ann = np.zeros(len(df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in df.columns:
            ann |= df[col].fillna(False).to_numpy(dtype=bool)
    return set(df.loc[ann, "key"].astype(str).tolist())


def _align_parquet_to_base(pq_path: Path, base: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(pq_path, columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"])
    DC.assert_no_casmi(df["dataset"].astype(str).unique().tolist())
    key_df = base[["dataset", "molecule_id", "key", "orig_row"]].copy()
    key_df["_row_idx"] = np.arange(len(key_df), dtype=np.int64)
    merged = key_df.merge(df, on=["dataset", "molecule_id", "key", "orig_row"], how="left").sort_values("_row_idx")
    return merged["h2"].to_numpy(dtype=np.float64), merged["h1_bce"].to_numpy(dtype=np.float64)


def _standalone_metrics(base: pd.DataFrame, is_dev04_row: np.ndarray, scores: np.ndarray, cut: int = 25) -> dict[str, Any]:
    sl = is_dev04_row & base["in_shortlist"].to_numpy(dtype=bool)
    df = base.loc[sl, ["dataset", "molecule_id", "is_answer"]].copy()
    df["_sc"] = np.where(np.isfinite(scores[sl]), scores[sl], -1e9)

    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        top1: list[float] = []
        rr: list[float] = []
        for _, grp in sub.groupby(["dataset", "molecule_id"], sort=False):
            ans = grp["is_answer"].to_numpy(dtype=bool)
            if not ans.any():
                continue
            sc = grp["_sc"].to_numpy(dtype=np.float64)
            order = np.argsort(-sc, kind="mergesort")
            r = int(np.nonzero(ans[order])[0][0]) + 1
            top1.append(1.0 if r == 1 else 0.0)
            rr.append(1.0 / float(r) if r <= cut else 0.0)
        n = len(top1)
        return {
            "n": n,
            "top1": round(float(np.mean(top1)) if n else 0.0, 5),
            f"mrr@{cut}": round(float(np.mean(rr)) if n else 0.0, 5),
        }

    return {
        "enveda_0_4": _agg(df[df["dataset"] == "enveda_natural_products"]),
        "timsbench": _agg(df[df["dataset"] == "timsbench_plant_standards"]),
        "np_0_4": _agg(df[df["dataset"] == "public_natural_products"]),
        "gnps_0_4": _agg(df[df["dataset"] == "gnps_timstof_stress"]),
        "all_dev04": _agg(df),
    }


def _shortlist_indices(cand: pd.DataFrame, ctx: Mapping[str, Any]) -> np.ndarray:
    """Safe shortlist index extraction via `cube_hooks.shortlist_mask`."""
    return np.flatnonzero(CH.shortlist_mask(len(cand), ctx))


BOARD_WEIGHT_PRESETS: dict[str, dict[str, float]] = {
    "default": {
        "Class1_twins": 0.20,
        "Class2A_coconut": 0.22,
        "Class2B_unannot": 0.20,
        "Class3A_1hop": 0.23,
        "Class3B_cluster": 0.15,
    },
    "m6_joint": {
        "Class1_twins": 0.3398,
        "Class2A_coconut": 0.1807,
        "Class2B_unannot": 0.1147,
        "Class3A_1hop": 0.2208,
        "Class3B_cluster": 0.1440,
    },
    "m6_sub1_calibrated": {
        "Class1_twins": 0.3284,
        "Class2A_coconut": 0.1747,
        "Class2B_unannot": 0.1321,
        "Class3A_1hop": 0.2208,
        "Class3B_cluster": 0.1440,
    },
}


def _format_boardsim_cmp(cmp: Mapping[str, Any]) -> dict[str, Any]:
    ov = cmp["overall"]
    by_s = cmp["by_stratum"]
    expected = {
        pname: round(sum(float(w) * float(by_s[s]["delta"]) for s, w in pweights.items()), 6)
        for pname, pweights in BOARD_WEIGHT_PRESETS.items()
    }
    return {
        "overall": {
            "delta": round(float(ov["delta"]), 6),
            "ci95": [round(float(ov["ci_lo"]), 6), round(float(ov["ci_hi"]), 6)],
        },
        "expected_board_mrr_delta": expected,
        "by_stratum": {
            s: {
                "delta": round(float(by_s[s]["delta"]), 6),
                "ci95": [round(float(by_s[s]["ci_lo"]), 6), round(float(by_s[s]["ci_hi"]), 6)],
            }
            for s in BAC.STRATA
        },
    }


def _eval_arm(
    *,
    arm_name: str,
    pq_paths: Sequence[Path],
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    chans: Mapping[str, Any],
    spec: Mapping[str, Any],
    base_pm: pd.DataFrame,
    cube_dir: Path,
    ann_keys: set[str],
    is_dev04_row: np.ndarray,
    aligned_cache: dict[Path, tuple[np.ndarray, np.ndarray]],
    w_base: float,
    w_pub: float,
    h1_frac: float,
    bctx: Any,
    boards: Any,
    bdn_pairs: dict[str, Any],
    spec_w000: Any,
    res_w000: Any,
    res_w015: Any,
) -> dict[str, Any]:
    per_ckpt_all = [{"h2": aligned_cache[p][0], "h1_bce": aligned_cache[p][1]} for p in pq_paths]

    # Calibrate strictly over shortlisted candidates per molecule
    sl_mask_all = base["in_shortlist"].to_numpy(dtype=bool)
    sl_idx_all = np.flatnonzero(sl_mask_all)
    mol_keys_all = list(dict.fromkeys(zip(base["dataset"].astype(str), base["molecule_id"].astype(str))))
    key_to_mi = {k: i for i, k in enumerate(mol_keys_all)}
    mol_arr_all = np.array(
        [key_to_mi[(d, m)] for d, m in zip(base["dataset"].astype(str), base["molecule_id"].astype(str))],
        dtype=np.int64,
    )
    per_ckpt_sl = [
        {"h2": rec["h2"][sl_idx_all], "h1_bce": rec["h1_bce"][sl_idx_all]}
        for rec in per_ckpt_all
    ]
    ens_sl, cal_info = calibrate_and_average_ensemble_scores(
        per_ckpt_sl,
        mol_arr_all[sl_idx_all],
        len(mol_keys_all),
        calibrate_per_query_zscore=True,
        renormalize_ensemble_z=True,
    )

    z_h2_full = np.zeros(len(base), dtype=np.float64)
    z_h1_full = np.zeros(len(base), dtype=np.float64)
    z_h2_full[sl_idx_all] = ens_sl["z_h2"]
    z_h1_full[sl_idx_all] = ens_sl["z_h1_bce"]
    z_h12_full = (1.0 - h1_frac) * z_h2_full + h1_frac * z_h1_full

    standalone = _standalone_metrics(base, is_dev04_row, z_h12_full)

    # Index calibrated shortlist z-scores per dataset for dev04_cube hook
    ds_arr = base["dataset"].astype(str).to_numpy()
    is_pub_all = np.array([str(k) not in ann_keys for k in base["key"].astype(str).tolist()], dtype=bool)
    by_ds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ds in DC.DEV_DATASETS:
        m = ds_arr == ds
        by_ds[ds] = (z_h2_full[m], z_h1_full[m], is_pub_all[m])

    def _run_cube_mode(blend_mode: str, wb: float, wp: float) -> tuple[pd.DataFrame, dict[str, Any], float]:
        max_err = 0.0

        def _hook(ds: str, ctx: dict[str, Any]):
            nonlocal max_err
            DC.assert_no_casmi([ds])
            tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            cand = ctx["candidates"]
            sl_idx = _shortlist_indices(cand, ctx)
            if len(sl_idx) == 0:
                return tot_base, lib_v, cut_v
            zh2_ds, zh1_ds, pub_ds = by_ds[str(ds)]
            prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
            sp_spec = ctx.get("spec") or {}
            a_w = (
                float(combiner.resolve(sp_spec.get("weight_set")).get("a", 0.0))
                if sp_spec.get("weight_set")
                else 0.0
            )
            fllr = (
                np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0)
                if "formula_llr" in cand.columns
                else np.zeros(len(cand), dtype=np.float64)
            )
            tot_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0)
            sp_base_sl = tot_base_sl - prior[sl_idx] - a_w * fllr[sl_idx]
            mol_sl = np.asarray(ctx["mol_arr"], dtype=np.int64)[sl_idx]
            sp_new_sl, binfo = apply_conditional_variance_locked_blend(
                sp_base_sl,
                zh2_ds[sl_idx],
                zh1_ds[sl_idx],
                mol_sl,
                len(ctx["mols"]),
                base_score=tot_base_sl,
                is_pubchem_only=pub_ds[sl_idx],
                mode=blend_mode,
                w_base=wb,
                w_pub=wp,
                h1_frac=h1_frac,
            )
            max_err = max(max_err, float(binfo["max_abs_std_ratio_err"]))
            tot_new = np.asarray(tot_base, dtype=np.float64).copy()
            tot_new[sl_idx] = tot_base_sl + (sp_new_sl - sp_base_sl)
            return tot_new, lib_v, cut_v

        pm = J.score_arrangement_on_cube(
            molecules, base, chans, spec, tier="dev04", modes=MODES, hook=_hook, cube_dir=cube_dir
        )
        cmp = J.compare_per_molecule(molecules, base_pm, pm, tier="dev04", modes=MODES, n_boot=2000)
        summary_cmp = {
            m: {
                s: {
                    "diff": round(float(cmp[m][s]["diff"]), 6),
                    "ci95": [round(float(cmp[m][s]["ci95"][0]), 6), round(float(cmp[m][s]["ci95"][1]), 6)],
                }
                for s in SLICES
                if s in cmp[m]
            }
            for m in MODES
        }
        return pm, summary_cmp, max_err

    pm_unif, cmp_unif, err_unif = _run_cube_mode("uniform", w_base, w_base)
    pm_cond, cmp_cond, err_cond = _run_cube_mode("mol_top1_pubchem", w_base, w_pub)

    # Check ev-70f7877841ae4d90 rank at uniform w_base (0.020)
    row_b = base_pm[base_pm["molecule_id"].astype(str) == KILL_CHECK_MOLECULE_ID]
    row_u = pm_unif[pm_unif["molecule_id"].astype(str) == KILL_CHECK_MOLECULE_ID]
    kill_chk = {
        m: {
            "base_rr": round(float(row_b[f"rr_{m}"].iloc[0]), 6),
            "variant_rr": round(float(row_u[f"rr_{m}"].iloc[0]), 6),
            "regressed": bool(float(row_u[f"rr_{m}"].iloc[0]) < float(row_b[f"rr_{m}"].iloc[0]) - 1e-9),
        }
        for m in MODES
    }

    # boardsim_ac --split dev_2_3 using per-checkpoint raw scores calibrated strictly over boardsim's in_shortlist
    # Build (ds, mid) -> key -> list of (h2_k, h1_k)
    lookup_raw: dict[tuple[str, str], dict[str, tuple[list[float], list[float]]]] = {}
    ds_col = base["dataset"].astype(str).to_numpy()
    mid_col = base["molecule_id"].astype(str).to_numpy()
    key_col = base["key"].astype(str).to_numpy()
    h2_mats = [rec["h2"] for rec in per_ckpt_all]
    h1_mats = [rec["h1_bce"] for rec in per_ckpt_all]
    for i in range(len(base)):
        if not is_dev04_row[i]:
            continue
        mk = (ds_col[i], mid_col[i])
        d_m = lookup_raw.setdefault(mk, {})
        d_m[key_col[i]] = ([float(h[i]) for h in h2_mats], [float(h[i]) for h in h1_mats])

    max_err_bs = 0.0
    orig_prepare = BAC._prepare_molecule_stage1_stage2

    def _wrapped_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs):
        nonlocal max_err_bs
        df, excl = orig_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs)
        mol_map = lookup_raw.get((str(ds), str(mid)))
        if df.empty or not mol_map:
            return df, excl
        sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) < 2:
            return df, excl
        keys_sl = df["key"].astype(str).to_numpy()[sl_idx]
        n_k = len(pq_paths)
        per_k_sl = []
        for k in range(n_k):
            h2_k = np.array([mol_map[key][0][k] if key in mol_map else np.nan for key in keys_sl], dtype=np.float64)
            h1_k = np.array([mol_map[key][1][k] if key in mol_map else np.nan for key in keys_sl], dtype=np.float64)
            per_k_sl.append({"h2": h2_k, "h1_bce": h1_k})
        if not any(np.isfinite(r["h2"]).any() for r in per_k_sl):
            return df, excl

        mol_z = np.zeros(len(sl_idx), dtype=np.int64)
        ens_m, _ = calibrate_and_average_ensemble_scores(
            per_k_sl, mol_z, 1, calibrate_per_query_zscore=True, renormalize_ensemble_z=True
        )
        masked = c_ctx.mol_info[(ds, mid)]["truth_keys"] if stratum == "Class2B_unannot" else None
        is_pub_sl = np.array(
            [not BAC._is_key_annotated(k, c_ctx.flags_by_key, masked_keys=masked) for k in keys_sl],
            dtype=bool,
        )
        sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
        tot_b = df["tot_base"].to_numpy(dtype=np.float64).copy()
        sp_old_sl = sp_all[sl_idx].copy()
        sp_new_sl, binfo = apply_conditional_variance_locked_blend(
            sp_old_sl,
            ens_m["z_h2"],
            ens_m["z_h1_bce"],
            mol_z,
            1,
            base_score=tot_b[sl_idx],
            is_pubchem_only=is_pub_sl,
            mode="mol_top1_pubchem",
            w_base=w_base,
            w_pub=w_pub,
            h1_frac=h1_frac,
        )
        max_err_bs = max(max_err_bs, float(binfo["max_abs_std_ratio_err"]))
        delta_sl = sp_new_sl - sp_old_sl
        sp_all[sl_idx] = sp_new_sl
        tot_b[sl_idx] = tot_b[sl_idx] + delta_sl
        df["sp_all"] = sp_all
        df["tot_base"] = tot_b
        df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        return df, excl

    BAC._prepare_molecule_stage1_stage2 = _wrapped_prepare
    try:
        res_arm = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_w000, name=arm_name), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prepare

    bs_vs_base = _format_boardsim_cmp(BAC.compare_profiles(res_arm, res_w000))
    bs_vs_1seed = _format_boardsim_cmp(BAC.compare_profiles(res_arm, res_w015))
    return {
        "arm": arm_name,
        "parquets": [str(p) for p in pq_paths],
        "n_seeds": len(pq_paths),
        "calibration": cal_info,
        "standalone_h12": standalone,
        "dev04_uniform_w020": {"cmp_vs_no_w13c1": cmp_unif, "max_abs_std_ratio_err": err_unif},
        "dev04_t08_cond": {"cmp_vs_no_w13c1": cmp_cond, "max_abs_std_ratio_err": err_cond},
        "kill_check_ev_70f7877841ae4d90_w020": kill_chk,
        "boardsim_dev_2_3_t08_cond": {
            "max_abs_std_ratio_err": max_err_bs,
            "vs_base_no_w13c1": bs_vs_base,
            "vs_shipped_1seed_w015": bs_vs_1seed,
        },
        "_boardsim_res": res_arm,
        "_pm_cond": pm_cond,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate 1/2/3-seed W13-C1 ensembles on dev04_cube + boardsim dev_2_3")
    ap.add_argument("--arms-json", type=str, required=True, help="JSON dict of {arm_name: [parquet_paths...]}")
    ap.add_argument("--w-base", type=float, default=0.020)
    ap.add_argument("--w-pub", type=float, default=0.35)
    ap.add_argument("--h1-frac", type=float, default=DEFAULT_H1_FRAC)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(list(argv) if argv is not None else None)

    arms_spec: dict[str, list[str]] = json.loads(args.arms_json)
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, molecules, base, chans = DC.load_cube(cube_dir, channels=list(CUBE_CHANNELS))
    DC.assert_no_casmi(molecules["dataset"].astype(str).unique().tolist())

    fold_ok = molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"})
    dev_mols = molecules.loc[fold_ok & molecules["is_dev04"].astype(bool)]
    allowed = set(zip(dev_mols["dataset"].astype(str), dev_mols["molecule_id"].astype(str)))
    is_dev04_row = np.array(
        [(d, m) in allowed for d, m in zip(base["dataset"].astype(str), base["molecule_id"].astype(str))],
        dtype=bool,
    )
    ann_keys = _load_annotated_keys()

    _log("Scoring dev04 baseline (wave_d_s4_t1a_v2_t1c, no W13-C1)...")
    base_pm = J.score_arrangement_on_cube(
        molecules, base, chans, spec, tier="dev04", modes=MODES, hook=apply_t1a_v2_t1c, cube_dir=cube_dir
    )

    # Pre-align all unique parquets once
    aligned_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    for p_list in arms_spec.values():
        for ps in p_list:
            p = Path(ps)
            if p not in aligned_cache:
                _log(f"Aligning {p.name} ...")
                aligned_cache[p] = _align_parquet_to_base(p, base)

    # Setup boardsim_ac --split dev_2_3 (0 sealed_1_3 reads!)
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_dev, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(manifest_dev, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True)
    bdn_pairs: dict[str, Any] = {}

    spec_w015 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_w000 = replace(
        spec_w015,
        name="base_no_w13c1",
        subformula_ranker_weight=0.0,
        subformula_ranker_conditional_mode=None,
        subformula_ranker_conditional_weight=None,
    )
    _log("Scoring boardsim_ac dev_2_3 baselines (w=0.000 & shipped w=0.015)...")
    res_w000 = BAC.evaluate_profile_across_boards(bctx, boards, spec_w000, precomputed_bdn_pairs=bdn_pairs)
    res_w015 = BAC.evaluate_profile_across_boards(bctx, boards, spec_w015, precomputed_bdn_pairs=bdn_pairs)

    results: dict[str, Any] = {}
    bs_res_map: dict[str, Any] = {}
    pm_cond_map: dict[str, pd.DataFrame] = {}
    for arm_name, p_list in arms_spec.items():
        _log(f"=== Evaluating arm: {arm_name} ({len(p_list)} seed(s)) ===")
        arm_rep = _eval_arm(
            arm_name=arm_name,
            pq_paths=[Path(ps) for ps in p_list],
            molecules=molecules,
            base=base,
            chans=chans,
            spec=spec,
            base_pm=base_pm,
            cube_dir=cube_dir,
            ann_keys=ann_keys,
            is_dev04_row=is_dev04_row,
            aligned_cache=aligned_cache,
            w_base=float(args.w_base),
            w_pub=float(args.w_pub),
            h1_frac=float(args.h1_frac),
            bctx=bctx,
            boards=boards,
            bdn_pairs=bdn_pairs,
            spec_w000=spec_w000,
            res_w000=res_w000,
            res_w015=res_w015,
        )
        bs_res_map[arm_name] = arm_rep.pop("_boardsim_res")
        pm_cond_map[arm_name] = arm_rep.pop("_pm_cond")
        results[arm_name] = arm_rep

    # Add head-to-head boardsim & dev04_cube comparison vs seedA_t07 if present
    if "seedA_t07" in bs_res_map:
        for arm_name, r_arm in bs_res_map.items():
            if arm_name != "seedA_t07":
                results[arm_name]["boardsim_dev_2_3_t08_cond"]["vs_seedA_t07_t08"] = _format_boardsim_cmp(
                    BAC.compare_profiles(r_arm, bs_res_map["seedA_t07"])
                )
                cmp_sa = J.compare_per_molecule(
                    molecules, pm_cond_map["seedA_t07"], pm_cond_map[arm_name], tier="dev04", modes=MODES, n_boot=2000
                )
                results[arm_name]["dev04_t08_cond"]["cmp_vs_seedA_t07"] = {
                    m: {
                        s: {
                            "diff": round(float(cmp_sa[m][s]["diff"]), 6),
                            "ci95": [round(float(cmp_sa[m][s]["ci95"][0]), 6), round(float(cmp_sa[m][s]["ci95"][1]), 6)],
                        }
                        for s in SLICES
                        if s in cmp_sa[m]
                    }
                    for m in MODES
                }

    out_payload = {
        "schema": "w14_t28_ensemble_eval/v1",
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "w_base": float(args.w_base),
        "w_pub": float(args.w_pub),
        "h1_frac": float(args.h1_frac),
        "arms": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _log(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
