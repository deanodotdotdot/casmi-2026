"""Wave 14 T08: Strict 5-fold nested OOF on dev04_cube + boardsim_ac dev_2_3 evaluation.

Strict rules:
  - 0 CU (local CPU only, OMP_NUM_THREADS=1).
  - ZERO CASMI reads (`assert_no_casmi` enforced; `casmi_files_read == 0`).
  - ZERO reads of `sealed_1_3` in this tuning/selection script (only `dev_2_3`).
  - Recomputes W13-C1 z-scores strictly over each molecule's shortlist from raw
    `h2` and `h1_bce` via `pipeline.subformula_ranker.conditional_blend.blend_from_raw_w13c1`
    (exact production parity with `scorer.py:97-108,473-474`, fixing the T05 all-candidate
    z-score mismatch).
  - Exact 0% prior shrinkage (`max_abs_std_ratio_err < 1e-12`), frozen priors, `w >= 0`,
    zero candidate-level prior distortion (same scalar `w_m` for all candidates of molecule `m`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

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
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import combiner  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import (  # noqa: E402
    DEFAULT_H1_FRAC,
    DEFAULT_W_BASE,
    blend_from_raw_w13c1,
)

W13C1_SCORES_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
CAND_FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "dev04_and_boardsim_dev23.json"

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
W_PUB_GRID: tuple[float, ...] = (0.15, 0.20, 0.25, 0.30)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_annotated_key_set() -> set[str]:
    """Load exact set of annotated keys (`any(ANNOTATION_FLAGS)`) from cached index flags."""
    df = pq.read_table(CAND_FLAGS_PQ).to_pandas()
    ann = np.zeros(len(df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in df.columns:
            ann |= df[col].fillna(False).to_numpy(dtype=bool)
    return set(df.loc[ann, "key"].astype(str).tolist())


def _format_cmp(cmp: dict[str, Any]) -> dict[str, Any]:
    return {
        m: {
            s: {
                "base": round(float(cmp[m][s]["base"]), 6),
                "variant": round(float(cmp[m][s]["variant"]), 6),
                "diff": round(float(cmp[m][s]["diff"]), 6),
                "ci95": [
                    round(float(cmp[m][s]["ci95"][0]), 6),
                    round(float(cmp[m][s]["ci95"][1]), 6),
                ],
                "n": int(cmp[m][s]["n"]),
            }
            for s in SLICES
            if s in cmp[m]
        }
        for m in MODES
    }


def _strict_pass(cmp: dict[str, Any]) -> bool:
    return all(
        float(cmp[m]["enveda_0_4"]["diff"]) >= -1e-9
        and float(cmp[m]["timsbench"]["diff"]) >= -1e-9
        for m in MODES
    )


def _run_nested_oof(
    molecules: pd.DataFrame,
    base_pm: pd.DataFrame,
    shipped_pm: pd.DataFrame,
    cfg_names: list[str],
    cfg_pms: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Strict 5-fold nested OOF: select on 4 folds (max dev_pubchem_only s.t. env/tb>=0 all 3 modes)."""
    mids_all = molecules["molecule_id"].astype(str).tolist()
    b_idx = base_pm.set_index(base_pm["molecule_id"].astype(str)).reindex(mids_all)
    cfg_indexed = {
        name: cfg_pms[name].set_index(cfg_pms[name]["molecule_id"].astype(str)).reindex(mids_all)
        for name in cfg_names
    }

    fold_arr = molecules["fold"].astype(str).to_numpy()
    is_dev04 = molecules["is_dev04"].to_numpy(dtype=bool)
    is_env = (molecules["dataset"].astype(str) == "enveda_natural_products").to_numpy() & is_dev04
    is_tb = (molecules["dataset"].astype(str) == "timsbench_plant_standards").to_numpy() & is_dev04
    is_pub_mol = molecules["pubchem_only"].to_numpy(dtype=bool) & is_dev04

    chosen_by_fold: dict[str, str] = {}
    oof_pm = b_idx.copy()

    for f_val in ("0", "1", "2", "3", "4"):
        tr = is_dev04 & (fold_arr != f_val)
        va = is_dev04 & (fold_arr == f_val)
        best_name: str | None = None
        best_pub_gain = -1e9
        for cname in cfg_names:
            v_idx = cfg_indexed[cname]
            ok_tr = True
            for m in MODES:
                ra = np.nan_to_num(b_idx[f"rr_{m}"].to_numpy(np.float64), nan=0.0)
                rb = np.nan_to_num(v_idx[f"rr_{m}"].to_numpy(np.float64), nan=0.0)
                if (is_env & tr).any() and float((rb[is_env & tr] - ra[is_env & tr]).mean()) < -1e-9:
                    ok_tr = False
                    break
                if (is_tb & tr).any() and float((rb[is_tb & tr] - ra[is_tb & tr]).mean()) < -1e-9:
                    ok_tr = False
                    break
            if not ok_tr:
                continue
            ra_nr = np.nan_to_num(b_idx["rr_noref"].to_numpy(np.float64), nan=0.0)
            rb_nr = np.nan_to_num(v_idx["rr_noref"].to_numpy(np.float64), nan=0.0)
            pub_gain = float((rb_nr[is_pub_mol & tr] - ra_nr[is_pub_mol & tr]).mean())
            if pub_gain > best_pub_gain:
                best_pub_gain = pub_gain
                best_name = cname
        if best_name is None:
            best_name = "NONE_FALLBACK_BASE"
        chosen_by_fold[f_val] = best_name
        if best_name in cfg_indexed:
            v_idx = cfg_indexed[best_name]
            for m in MODES:
                oof_pm.loc[va, f"rr_{m}"] = v_idx.loc[va, f"rr_{m}"]
                oof_pm.loc[va, f"place_{m}"] = v_idx.loc[va, f"place_{m}"]

    oof_pm_reset = oof_pm.reset_index(drop=True)
    cmp_vs_base = J.compare_per_molecule(molecules, base_pm, oof_pm_reset, tier="dev04", modes=MODES, n_boot=2000)
    cmp_vs_shipped = J.compare_per_molecule(molecules, shipped_pm, oof_pm_reset, tier="dev04", modes=MODES, n_boot=2000)
    counts = Counter(chosen_by_fold.values())
    return {
        "chosen_by_fold": chosen_by_fold,
        "consensus": counts.most_common(1)[0][0],
        "consensus_count": int(counts.most_common(1)[0][1]),
        "strict_pass_vs_base": _strict_pass(cmp_vs_base),
        "strict_pass_vs_shipped": _strict_pass(cmp_vs_shipped),
        "vs_base": _format_cmp(cmp_vs_base),
        "vs_shipped_w015": _format_cmp(cmp_vs_shipped),
    }


def build_configs() -> list[dict[str, Any]]:
    cfgs: list[dict[str, Any]] = [
        {
            "name": "uniform_w015",
            "mode": "uniform",
            "w_base": DEFAULT_W_BASE,
            "w_pub": DEFAULT_W_BASE,
            "h1_frac": DEFAULT_H1_FRAC,
        }
    ]
    for mode in ("mol_top1_pubchem", "mol_top3_pubchem_frac"):
        for wp in W_PUB_GRID:
            cfgs.append(
                {
                    "name": f"{mode}_w{int(round(wp * 1000)):03d}",
                    "mode": mode,
                    "w_base": DEFAULT_W_BASE,
                    "w_pub": wp,
                    "h1_frac": DEFAULT_H1_FRAC,
                }
            )
    return cfgs


def _format_boardsim_cmp(cmp: dict[str, Any]) -> dict[str, Any]:
    ov = cmp["overall"]
    by_s = cmp["by_stratum"]
    return {
        "overall": {
            "delta": round(float(ov["delta"]), 6),
            "ci95": [round(float(ov["ci_lo"]), 6), round(float(ov["ci_hi"]), 6)],
        },
        "by_stratum": {
            s: {
                "delta": round(float(by_s[s]["delta"]), 6),
                "ci95": [round(float(by_s[s]["ci_lo"]), 6), round(float(by_s[s]["ci_hi"]), 6)],
            }
            for s in BAC.STRATA
        },
    }


def main() -> int:
    t0 = time.monotonic()
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, molecules, base, chans = DC.load_cube(
        cube_dir,
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"],
    )
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())

    # Load RAW h2 and h1_bce (NEVER precomputed all-candidate z_h2/z_h1_bce!)
    w_df = pd.read_parquet(
        W13C1_SCORES_PQ,
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
    )
    DC.assert_no_casmi(w_df["dataset"].unique().tolist())
    key_df = base[["dataset", "molecule_id", "key", "orig_row"]].copy()
    key_df["_row_idx"] = np.arange(len(key_df), dtype=np.int64)
    merged = key_df.merge(w_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left").sort_values("_row_idx")
    h2_all = merged["h2"].to_numpy(dtype=np.float64)
    h1_all = merged["h1_bce"].to_numpy(dtype=np.float64)

    ann_keys = load_annotated_key_set()
    is_pub_all = np.array([str(k) not in ann_keys for k in base["key"].astype(str).tolist()], dtype=bool)
    _log(
        f"Loaded raw h2/h1_bce ({int(np.isfinite(h2_all).sum()):,}/{len(h2_all):,} finite) "
        f"and {len(ann_keys):,} annotated keys (dev04_cube is_pub={is_pub_all.mean()*100:.1f}%)"
    )

    ds_arr = base["dataset"].astype(str).to_numpy()
    by_ds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ds in DC.DEV_DATASETS:
        m = ds_arr == ds
        by_ds[ds] = (h2_all[m], h1_all[m], is_pub_all[m])

    # 1. Baseline: wave_d_s4_t1a_v2_t1c (no W13-C1)
    base_pm = J.score_arrangement_on_cube(
        molecules, base, chans, spec, tier="dev04", modes=MODES, hook=apply_t1a_v2_t1c, cube_dir=cube_dir
    )

    cfgs = build_configs()
    cfg_pms: dict[str, pd.DataFrame] = {}
    cfg_stats: dict[str, dict[str, Any]] = {}

    _log(f"Evaluating {len(cfgs)} configs on dev04_cube (recomputed per-shortlist z-scores)...")
    for cfg in cfgs:
        max_err = 0.0
        total_blended = 0
        total_elevated = 0

        def _make_hook(c_spec: dict[str, Any]):
            def _hook(ds: str, ctx: dict[str, Any]):
                nonlocal max_err, total_blended, total_elevated
                DC.assert_no_casmi([ds])
                tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
                short = np.asarray(ctx["short"], dtype=bool)
                sl_idx = np.flatnonzero(short)
                if len(sl_idx) == 0:
                    return tot_base, lib_v, cut_v

                h2_ds, h1_ds, pub_ds = by_ds[str(ds)]
                cand = ctx["candidates"]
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
                n_mol = len(ctx["mols"])

                sp_new_sl, binfo = blend_from_raw_w13c1(
                    sp_base_sl,
                    h2_ds[sl_idx],
                    h1_ds[sl_idx],
                    mol_sl,
                    n_mol,
                    base_score=tot_base_sl,
                    is_pubchem_only=pub_ds[sl_idx],
                    mode=c_spec["mode"],
                    w_base=c_spec["w_base"],
                    w_pub=c_spec["w_pub"],
                    h1_frac=c_spec["h1_frac"],
                )
                err = float(binfo["max_abs_std_ratio_err"])
                if err > max_err:
                    max_err = err
                total_blended += int(binfo["molecules_blended"])
                total_elevated += int(binfo["molecules_elevated"])

                tot_new = tot_base.copy()
                tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
                return tot_new, lib_v, cut_v

            return _hook

        pm = J.score_arrangement_on_cube(
            molecules, base, chans, spec, tier="dev04", modes=MODES, hook=_make_hook(cfg), cube_dir=cube_dir
        )
        cfg_pms[cfg["name"]] = pm
        cfg_stats[cfg["name"]] = {
            "max_abs_std_ratio_err": max_err,
            "molecules_blended": total_blended,
            "molecules_elevated": total_elevated,
        }

    shipped_pm = cfg_pms["uniform_w015"]
    cfg_results: dict[str, Any] = {}
    for cfg in cfgs:
        cname = cfg["name"]
        cmp_base = J.compare_per_molecule(molecules, base_pm, cfg_pms[cname], tier="dev04", modes=MODES, n_boot=2000)
        cmp_ship = J.compare_per_molecule(molecules, shipped_pm, cfg_pms[cname], tier="dev04", modes=MODES, n_boot=2000)
        st_base = _strict_pass(cmp_base)
        st_ship = _strict_pass(cmp_ship)
        cfg_results[cname] = {
            **cfg,
            **cfg_stats[cname],
            "strict_pass_vs_base": st_base,
            "strict_pass_vs_shipped": st_ship,
            "vs_base": _format_cmp(cmp_base),
            "vs_shipped_w015": _format_cmp(cmp_ship),
        }
        nr_b = cmp_base["noref"]
        nr_s = cmp_ship["noref"]
        _log(
            f"  {cname:28s} strict(base/ship)={int(st_base)}/{int(st_ship)} "
            f"err={cfg_stats[cname]['max_abs_std_ratio_err']:.2e} | "
            f"vs_base: env={nr_b['enveda_0_4']['diff']:+.4f} tb={nr_b['timsbench']['diff']:+.4f} "
            f"np04={nr_b['np_0_4']['diff']:+.4f} dev={nr_b['dev_0_4']['diff']:+.4f} pub={nr_b['dev_pubchem_only']['diff']:+.4f} | "
            f"vs_w015: env={nr_s['enveda_0_4']['diff']:+.4f} tb={nr_s['timsbench']['diff']:+.4f} "
            f"dev={nr_s['dev_0_4']['diff']:+.4f} pub={nr_s['dev_pubchem_only']['diff']:+.4f}"
        )

    # 2. Strict 5-fold nested OOF (head-to-head: top1 vs top3 vs combined)
    top1_names = [c["name"] for c in cfgs if c["mode"] == "mol_top1_pubchem"]
    top3_names = [c["name"] for c in cfgs if c["mode"] == "mol_top3_pubchem_frac"]
    both_names = top1_names + top3_names

    _log("=== Strict 5-fold nested OOF on dev04_cube ===")
    nested_top1 = _run_nested_oof(molecules, base_pm, shipped_pm, top1_names, cfg_pms)
    nested_top3 = _run_nested_oof(molecules, base_pm, shipped_pm, top3_names, cfg_pms)
    nested_both = _run_nested_oof(molecules, base_pm, shipped_pm, both_names, cfg_pms)

    for label, res in (("mol_top1_pubchem", nested_top1), ("mol_top3_pubchem_frac", nested_top3), ("combined", nested_both)):
        nr_b = res["vs_base"]["noref"]
        nr_s = res["vs_shipped_w015"]["noref"]
        _log(
            f"  [OOF {label:22s}] consensus={res['consensus']} ({res['consensus_count']}/5) "
            f"strict(b/s)={int(res['strict_pass_vs_base'])}/{int(res['strict_pass_vs_shipped'])} | "
            f"vs_base: env={nr_b['enveda_0_4']['diff']:+.4f} tb={nr_b['timsbench']['diff']:+.4f} "
            f"dev={nr_b['dev_0_4']['diff']:+.4f} pub={nr_b['dev_pubchem_only']['diff']:+.4f} | "
            f"vs_w015: dev={nr_s['dev_0_4']['diff']:+.4f} pub={nr_s['dev_pubchem_only']['diff']:+.4f}"
        )

    # 3. boardsim_ac on OPEN dev_2_3 split (ZERO reads of sealed_1_3!)
    _log("=== Evaluating on boardsim_ac --split dev_2_3 (20 x 400) ===")
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev23 = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards_dev23 = BAC.sample_virtual_boards(manifest_dev23, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(manifest_dev23, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True)
    bdn_pairs: dict[str, Any] = {}

    # Base profile (live Track 2 Reach + live W13-C1 w=0.015, exact 0.492-family profile)
    spec_w015 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_w000 = replace(
        spec_w015,
        name="base_no_w13c1",
        subformula_ranker_weight=0.0,
        subformula_ranker_conditional_mode=None,
        subformula_ranker_conditional_weight=None,
    )

    res_w000 = BAC.evaluate_profile_across_boards(bctx, boards_dev23, spec_w000, precomputed_bdn_pairs=bdn_pairs)
    res_w015 = BAC.evaluate_profile_across_boards(bctx, boards_dev23, spec_w015, precomputed_bdn_pairs=bdn_pairs)
    _log(
        f"  [dev_2_3] base_no_w13c1  ov={res_w000['mean_mrr']:.5f} "
        f"C1={res_w000['per_stratum']['Class1_twins']:.5f} "
        f"C2A={res_w000['per_stratum']['Class2A_coconut']:.5f} "
        f"C2B={res_w000['per_stratum']['Class2B_unannot']:.5f}"
    )
    _log(
        f"  [dev_2_3] shipped_w015   ov={res_w015['mean_mrr']:.5f} "
        f"C1={res_w015['per_stratum']['Class1_twins']:.5f} "
        f"C2A={res_w015['per_stratum']['Class2A_coconut']:.5f} "
        f"C2B={res_w015['per_stratum']['Class2B_unannot']:.5f}"
    )

    # Evaluate every config through conditional_blend.blend_from_raw_w13c1 via clean Stage1/2 hook
    orig_prepare = BAC._prepare_molecule_stage1_stage2
    boardsim_dev23_out: dict[str, Any] = {
        "split": "dev_2_3",
        "split_summary": BAD.split_summary(manifest_full),
        "n_boards": 20,
        "board_size": 400,
        "base_profile": spec_w015.name,
        "unsupported_knobs": list(spec_w015.unsupported_knobs),
        "base_no_w13c1": {
            "mean_mrr": round(float(res_w000["mean_mrr"]), 6),
            "per_stratum": {k: round(float(v), 6) for k, v in res_w000["per_stratum"].items()},
        },
        "shipped_w015": {
            "mean_mrr": round(float(res_w015["mean_mrr"]), 6),
            "per_stratum": {k: round(float(v), 6) for k, v in res_w015["per_stratum"].items()},
            "vs_no_w13c1": _format_boardsim_cmp(BAC.compare_profiles(res_w015, res_w000, n_boot=2000)),
        },
        "configs": {},
    }

    for cfg in cfgs:
        cname = cfg["name"]
        max_bs_err = 0.0

        def _make_bs_prepare(c_spec: dict[str, Any]):
            def _wrapped_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs):
                nonlocal max_bs_err
                # Run with native W13-C1 disabled (weight=0.0) so conditional_blend.py is the sole W13-C1 path
                df, excl = orig_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs)
                if df.empty or "w13c1_h2" not in df.columns or "w13c1_h1_bce" not in df.columns:
                    return df, excl
                sl_mask = df["in_shortlist"].to_numpy(dtype=bool)
                sl_idx = np.flatnonzero(sl_mask)
                if len(sl_idx) < 2:
                    return df, excl

                h2_sl = df["w13c1_h2"].to_numpy(dtype=np.float64)[sl_idx]
                h1_sl = df["w13c1_h1_bce"].to_numpy(dtype=np.float64)[sl_idx]
                if not (np.isfinite(h2_sl).any() or np.isfinite(h1_sl).any()):
                    return df, excl

                keys_sl = df["key"].astype(str).to_numpy()[sl_idx]
                masked = c_ctx.mol_info[(ds, mid)]["truth_keys"] if stratum == "Class2B_unannot" else None
                is_pub_sl = np.array(
                    [not BAC._is_key_annotated(k, c_ctx.flags_by_key, masked_keys=masked) for k in keys_sl],
                    dtype=bool,
                )

                sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
                tot_b = df["tot_base"].to_numpy(dtype=np.float64).copy()
                sp_old_sl = sp_all[sl_idx].copy()
                mol_z = np.zeros(len(sl_idx), dtype=np.int64)

                sp_new_sl, binfo = blend_from_raw_w13c1(
                    sp_old_sl,
                    h2_sl,
                    h1_sl,
                    mol_z,
                    1,
                    base_score=tot_b[sl_idx],
                    is_pubchem_only=is_pub_sl,
                    mode=c_spec["mode"],
                    w_base=c_spec["w_base"],
                    w_pub=c_spec["w_pub"],
                    h1_frac=c_spec["h1_frac"],
                )
                err = float(binfo["max_abs_std_ratio_err"])
                if err > max_bs_err:
                    max_bs_err = err
                delta_sl = sp_new_sl - sp_old_sl
                sp_all[sl_idx] = sp_new_sl
                tot_b[sl_idx] = tot_b[sl_idx] + delta_sl
                df["sp_all"] = sp_all
                df["tot_base"] = tot_b
                df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
                return df, excl

            return _wrapped_prepare

        BAC._prepare_molecule_stage1_stage2 = _make_bs_prepare(cfg)
        try:
            res_c = BAC.evaluate_profile_across_boards(
                bctx, boards_dev23, replace(spec_w000, name=cname), precomputed_bdn_pairs=bdn_pairs
            )
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prepare

        cmp_000 = BAC.compare_profiles(res_c, res_w000, n_boot=2000)
        cmp_015 = BAC.compare_profiles(res_c, res_w015, n_boot=2000)
        boardsim_dev23_out["configs"][cname] = {
            **cfg,
            "max_abs_std_ratio_err": max_bs_err,
            "mean_mrr": round(float(res_c["mean_mrr"]), 6),
            "per_stratum": {k: round(float(v), 6) for k, v in res_c["per_stratum"].items()},
            "vs_no_w13c1": _format_boardsim_cmp(cmp_000),
            "vs_shipped_w015": _format_boardsim_cmp(cmp_015),
        }
        ov0 = cmp_000["overall"]
        s0 = cmp_000["by_stratum"]
        ov15 = cmp_015["overall"]
        s15 = cmp_015["by_stratum"]
        _log(
            f"  [dev_2_3] {cname:28s} err={max_bs_err:.2e} | "
            f"vs_0: ov={ov0['delta']:+.5f} C1={s0['Class1_twins']['delta']:+.5f} "
            f"C2A={s0['Class2A_coconut']['delta']:+.5f} C2B={s0['Class2B_unannot']['delta']:+.5f} | "
            f"vs_015: ov={ov15['delta']:+.5f} C2B={s15['Class2B_unannot']['delta']:+.5f}"
        )

    # Verify parity of uniform_w015 via conditional_blend.py against native boardsim_ac shipped_w015
    uniform_diff = abs(
        float(boardsim_dev23_out["configs"]["uniform_w015"]["mean_mrr"])
        - float(boardsim_dev23_out["shipped_w015"]["mean_mrr"])
    )
    _log(f"  Parity check |uniform_w015 - native shipped_w015| = {uniform_diff:.2e}")

    payload = {
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "zscore_scope": "per_molecule_shortlist_from_raw_h2_h1_bce",
        "dev04_cube": {
            "configs": cfg_results,
            "nested_5fold_oof": {
                "mol_top1_pubchem": nested_top1,
                "mol_top3_pubchem_frac": nested_top3,
                "combined": nested_both,
            },
        },
        "boardsim_ac_dev_2_3": boardsim_dev23_out,
        "uniform_parity_abs_diff": uniform_diff,
        "wall_seconds": round(time.monotonic() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved dev04 + boardsim dev_2_3 results -> {OUT_JSON} ({payload['wall_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
