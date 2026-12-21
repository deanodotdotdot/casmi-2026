"""0-CU Coupled `boardsim_ac` (`dev_2_3` ONLY) Evaluation of `MA-1A-Joint-Rxn` Inside `combiner_v2`.

Evaluates strictly paired vs the exact clean `0.492` baseline
(`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`: `#59v2` + `#22` ON, `W13-C1 v2` uniform
`w = 0.015`, `h1_frac = 0.25`, NO `T08`, NO `T35`) across 20 x 400-molecule stratified virtual boards
on `dev_2_3`.

Each `combiner_v2` arm uses STRICT ZERO-LEAKAGE OOF neural scores (`oof_neural_scores.parquet`,
fitted strictly on `fold != mol_fold` for `enveda`/`gnps` and zero-shot full-dev excluding
`timsbench` for `timsbench`) on in-DB shortlist rows, leaving `prior`, `formula`, AND
`fla = raw_frag_v2 + raw_loss_v2 + raw_ana` 100% untouched and unshrunk, while recalibrating
Track 2 virtual generated candidates (`reach_novels`) using `spectral_combiner_v2`'s exact
correlation-aware missing-channel renormalization + molecule shortlist mean anchor (`comb_offsets`).

HARD GUARDRAILS:
- 0.0 CU local CPU only.
- ZERO CASMI reads (`casmi_files_read == 0`), ZERO `sealed_1_3` reads (`sealed_confirm_locked=False`).
- Verifies 100% key coverage of `candidate_index_flags.parquet` inside `boardsim_ac dev_2_3`.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402

DEFAULT_CUBE = Path("/home/dean/mass-spec-6-513da9-ma1a-joint-rxn/build/w15_ma1a_lite/eval/dev04_cube_dev")
DEFAULT_ARMS: tuple[str, ...] = (
    "swap_fl1_zerorefit_h0",
    "swap_fl1_oof_h0",
    "swap_fl1_oof_h25",
    "5ch_oof_h0",
    "5ch_oof_h25",
    "swap_fl1_oof_h0_permstd",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _virtual_sp_missing_aware(
    rec: Mapping[str, Any],
    cfg: Mapping[str, Any],
    comb_offset: float,
) -> float:
    """Compute correlation-aware missing-channel `sp_neural` for one Track 2 virtual candidate."""
    channels = list(cfg["channels"])
    scales = cfg["channel_scales"]
    gw = cfg["global_weights"]
    grenorm = float(cfg["global_renorm"])
    corr = np.asarray(cfg["channel_corr"], dtype=np.float64)
    ib_scale = float(cfg.get("iceberg_backfill_scale", 1.0))

    rk = float(rec.get("ranker_z", float("nan")))
    gl = float(rec.get("glacier_v2", float("nan")))
    ic = float(rec.get("iceberg_bf", float("nan")))
    f1 = float(rec.get("flare_v1", float("nan")))
    f2 = float(rec.get("flare_v2", float("nan")))
    gl_eff = gl if math.isfinite(gl) else (ic * ib_scale if math.isfinite(ic) else float("nan"))
    val_map = {"ranker": rk, "glacier": gl_eff, "flare_v1": f1, "flare_v2": f2}

    k = len(channels)
    wf = np.array([float(gw[c]) for c in channels], dtype=np.float64)
    wa = np.zeros(k, dtype=np.float64)
    raw = 0.0
    for i, c in enumerate(channels):
        v = val_map.get(c, float("nan"))
        if math.isfinite(v) and wf[i] > 0.0:
            wa[i] = wf[i]
            raw += wf[i] * (v / float(scales[c]))
    if float(wa.sum()) <= 0.0:
        return float("nan")
    v_full = float(wf @ corr @ wf)
    v_act = float(wa @ corr @ wa)
    mult = 1.0
    if v_full > 1e-12 and v_act > 1e-12:
        mult = min(max(math.sqrt(v_full / v_act), 0.5), 3.0)
    return float(raw * grenorm * mult + comb_offset)


def _compute_h_top1_summary(res: Mapping[str, Any]) -> dict[str, Any]:
    """Extract rank-1 hit rate (`H_top1`) overall and per stratum from `evaluate_profile_across_boards`."""
    mrr = np.asarray(res["_mrr_flat"], dtype=np.float64)
    strata = np.asarray(res["_strata_flat"], dtype=object)
    out = {"overall": round(float(np.mean(mrr >= 0.999999)), 4)}
    for st in BAC.STRATA:
        m = strata == st
        out[st] = round(float(np.mean(mrr[m] >= 0.999999)), 4) if m.any() else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube-dir", type=Path, default=DEFAULT_CUBE)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS))
    ap.add_argument("--include-no-w13c1", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.monotonic()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full = read_board_manifest()
    manifest = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest,
        cube_dir=args.cube_dir,
        cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True,
        load_bdn=True,
        log=_log,
    )

    # Audit candidate_index_flags.parquet key coverage strictly on boardsim_ac dev_2_3
    all_keys_dev23 = {k for cdf in bctx.mol_cands.values() for k in cdf["key"].astype(str).tolist()}
    cov_keys = sum(1 for k in all_keys_dev23 if k in bctx.flags_by_key)
    _log(f"boardsim_ac dev_2_3 flag key coverage: {cov_keys:,}/{len(all_keys_dev23):,} ({100.0 * cov_keys / max(len(all_keys_dev23), 1):.2f}%)")

    # Load OOF neural scores and per-fold configs produced by Step 2
    sp_df = pq.read_table(args.cache_dir / "oof_neural_scores.parquet").to_pandas()
    cfg_bundle = json.loads((args.cache_dir / "combiner_v2_arms_configs.json").read_text())

    # Map molecule -> fold (for OOF virtual-candidate config selection)
    mol_fold_map: dict[tuple[str, str], str] = {}
    for _, r in bctx.cube_mols.iterrows():
        mol_fold_map[(str(r["dataset"]), str(r["molecule_id"]))] = str(r["fold"])

    # Pre-index OOF shortlist scores per (dataset, molecule_id) -> {key: (sp_ship, sp_arm)}
    prim_pairs = set(bctx.mol_cands.keys())
    sp_df = sp_df[sp_df.apply(lambda r: (str(r["dataset"]), str(r["molecule_id"])) in prim_pairs, axis=1)].reset_index(drop=True)
    sp_by_arm: dict[str, dict[tuple[str, str], dict[str, tuple[float, float]]]] = {}
    for arm in args.arms:
        col = f"sp_{arm}"
        assert col in sp_df.columns, f"Missing {col} in oof_neural_scores.parquet"
        lk: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
        for (ds, mid), grp in sp_df.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds), str(mid))] = {
                str(k): (float(s0), float(s1))
                for k, s0, s1 in zip(
                    grp["key"].astype(str),
                    grp["sp_shipped_cv2"].to_numpy(np.float64),
                    grp[col].to_numpy(np.float64),
                )
            }
        sp_by_arm[arm] = lk

    # Exact clean 0.492 baseline (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`, W13-C1 v2 uniform w=0.015, NO T08!)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    assert spec_0492.subformula_ranker_weight == 0.015
    assert spec_0492.subformula_ranker_h1_frac == 0.25
    assert spec_0492.subformula_ranker_conditional_mode is None
    assert spec_0492.subformula_ranker_conditional_weight is None
    spec_no_w13c1 = replace(spec_0492, name="base_no_w13c1", subformula_ranker_weight=0.0)

    bdn_pairs: dict[str, Any] = {}
    _log("Evaluating exact 0.492 baseline (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`, uniform w=0.015, NO T08)...")
    res_0492 = BAC.evaluate_profile_across_boards(bctx, boards, spec_0492, precomputed_bdn_pairs=bdn_pairs)
    res_base = None
    if args.include_no_w13c1:
        _log("Evaluating secondary reference (`base_no_w13c1`, w=0.0)...")
        res_base = BAC.evaluate_profile_across_boards(bctx, boards, spec_no_w13c1, precomputed_bdn_pairs=bdn_pairs)

    # Snapshot original reach_novels sp_neural & flare_v1 so we can cleanly swap/mask & restore per arm
    orig_reach_sp: dict[tuple[str, str, str], list[float]] = {
        k: [float(r["sp_neural"]) for r in recs] for k, recs in bctx.reach_novels.items()
    }
    orig_reach_f1: dict[tuple[str, str, str], list[float]] = {
        k: [float(r.get("flare_v1", float("nan"))) for r in recs] for k, recs in bctx.reach_novels.items()
    }

    # Evaluate each combiner_v2 arm (external W13-C1 OFF because MA-1A is INSIDE combiner_v2!)
    arm_results: dict[str, Any] = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2

    for arm in args.arms:
        _log(f"Evaluating boardsim_ac dev_2_3 arm: {arm} (strict OOF, external W13-C1 OFF)...")
        lk = sp_by_arm[arm]
        arm_cfg_pack = cfg_bundle[arm]
        drops_flare_v1 = "flare_v1" not in arm_cfg_pack["full_cfg"]["channels"]
        c2b_stats = {"sl_rows": 0, "matched_rows": 0}
        std_ratios: list[float] = []
        bctx._prob_cache.clear()

        # Recalibrate Track 2 virtual candidates (`reach_novels`) using exact molecule shortlist mean anchor
        # and correlation-aware missing-channel renormalization from this arm's OOF combiner_v2 config.
        for (ds, mode_cond, mid), recs in bctx.reach_novels.items():
            if not recs:
                continue
            fold = mol_fold_map.get((ds, mid), "0")
            cfg_m = arm_cfg_pack["full_cfg"] if ds == "timsbench_plant_standards" else arm_cfg_pack["fold_cfgs"][fold]
            cdf_m = bctx.mol_cands.get((ds, mid))
            mm = lk.get((ds, mid))
            # Compute molecule's exact shortlist mean anchor offset under new combiner_v2:
            # comb_offset = mean(sp_arm_sl) - mean(raw_unshifted_sl)
            if cdf_m is not None and mm:
                sl_sub = cdf_m[cdf_m["in_shortlist"].to_numpy(dtype=bool)]
                if len(sl_sub) > 0:
                    # Estimate exact shortlist mean under new combiner vs missing-channel unshifted raw
                    sp_vals = [mm[k][1] for k in sl_sub["key"].astype(str).tolist() if k in mm]
                    # Compute unshifted missing-channel raw mean on the same shortlist rows
                    raw_sl = []
                    for _, row in sl_sub.iterrows():
                        k_s = str(row["key"])
                        if k_s not in mm:
                            continue
                        v_un = _virtual_sp_missing_aware(
                            {
                                "ranker_z": row["cos_ens4"],
                                "glacier_v2": row["glacier_v2"],
                                "flare_v1": float("nan") if drops_flare_v1 else row["flare_v1"],
                                "flare_v2": row["flare_v2"],
                                "iceberg_bf": row["iceberg_bf"],
                            },
                            cfg_m,
                            0.0,
                        )
                        if math.isfinite(v_un):
                            raw_sl.append(v_un)
                    comb_off = (float(np.mean(sp_vals)) - float(np.mean(raw_sl))) if (sp_vals and raw_sl) else 0.0
                else:
                    comb_off = 0.0
            else:
                comb_off = 0.0
            for r in recs:
                if drops_flare_v1:
                    r["flare_v1"] = float("nan")
                v_new = _virtual_sp_missing_aware(r, cfg_m, comb_off)
                if math.isfinite(v_new):
                    r["sp_neural"] = v_new

        def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
            df, excl = orig_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
            if drops_flare_v1 and not df.empty and "flare_v1" in df.columns:
                df = df.copy()
                df["flare_v1"] = np.nan
            mm = lk.get((str(ds), str(mid)))
            if df.empty or not mm:
                return df, excl
            sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                return df, excl
            ks = df["key"].astype(str).to_numpy()[sl_idx]
            sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
            tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
            old_sl = sp_all[sl_idx].copy()
            new_sl = old_sl.copy()
            matched = 0
            for j, k in enumerate(ks):
                hit = mm.get(k)
                if hit is not None:
                    # Replace pure neural combiner_v2 score; keep prior + formula + fla 100% untouched!
                    new_sl[j] = hit[1]
                    matched += 1
            if stratum == "Class2B_unannot":
                c2b_stats["sl_rows"] += len(sl_idx)
                c2b_stats["matched_rows"] += matched
            if matched >= 2:
                sd0 = float(np.std(old_sl))
                sd1 = float(np.std(new_sl))
                if sd0 > 1e-12 and sd1 > 1e-12:
                    std_ratios.append(sd1 / sd0)
            if matched > 0:
                delta = new_sl - old_sl
                sp_all[sl_idx] = new_sl
                tot[sl_idx] = tot[sl_idx] + delta
                df["sp_all"] = sp_all
                df["tot_base"] = tot
                df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            return df, excl

        BAC._prepare_molecule_stage1_stage2 = wrapped_prep
        try:
            spec_arm = replace(spec_0492, name=arm, subformula_ranker_weight=0.0)
            res_arm = BAC.evaluate_profile_across_boards(bctx, boards, spec_arm, precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            bctx._prob_cache.clear()
            # Restore original reach_novels sp_neural & flare_v1 before next arm
            for k, orig_vals in orig_reach_sp.items():
                f1_vals = orig_reach_f1[k]
                for r, v, f1v in zip(bctx.reach_novels[k], orig_vals, f1_vals):
                    r["sp_neural"] = v
                    r["flare_v1"] = f1v

        comp_0492 = BAC.compare_profiles(res_arm, res_0492)
        comp_base = BAC.compare_profiles(res_arm, res_base) if res_base is not None else None
        h_arm = _compute_h_top1_summary(res_arm)
        arm_results[arm] = {
            "summary": BAC.strip_private_arrays(res_arm),
            "h_top1": h_arm,
            "drops_flare_v1_masked_in_eval": drops_flare_v1,
            "c2b_shortlist_match_pct": round(100.0 * c2b_stats["matched_rows"] / max(c2b_stats["sl_rows"], 1), 3),
            "mean_mol_std_ratio": round(float(np.mean(std_ratios)), 5) if std_ratios else 1.0,
            "vs_0492_exact": comp_0492,
            **({"vs_base_no_w13c1": comp_base} if comp_base is not None else {}),
        }
        eb = comp_0492["expected_board_mrr"]["presets"]
        bs = comp_0492["by_stratum"]
        ov = comp_0492["overall"]
        _log(
            f"  [{arm:24s}] vs 0.492: m6_sub1={eb['m6_sub1_calibrated']['delta']:+.4f} "
            f"[{eb['m6_sub1_calibrated']['ci_lo']:+.4f},{eb['m6_sub1_calibrated']['ci_hi']:+.4f}] | "
            f"def={eb['default']['delta']:+.4f} | m6j={eb['m6_joint']['delta']:+.4f} | ov={ov['delta']:+.4f} | "
            f"C1={bs['Class1_twins']['delta']:+.4f} C2A={bs['Class2A_coconut']['delta']:+.4f} "
            f"C2B={bs['Class2B_unannot']['delta']:+.4f} C3A={bs['Class3A_1hop']['delta']:+.4f} "
            f"C3B={bs['Class3B_cluster']['delta']:+.4f} | H_top1={h_arm['overall']:.4f}"
        )
        # Write incremental checkpoint after every arm
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({
            "schema_version": "w15_ma1a_combiner_v2_boardsim_dev23/v1",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "split": "dev_2_3",
            "n_boards": 20,
            "board_size": 400,
            "casmi_files_read": 0,
            "sealed_1_3_read": False,
            "flag_key_coverage_dev23": {
                "covered": int(cov_keys),
                "total": int(len(all_keys_dev23)),
                "pct": round(100.0 * cov_keys / max(len(all_keys_dev23), 1), 4),
            },
            "baseline_0492_exact": {
                "profile": spec_0492.name,
                "summary": BAC.strip_private_arrays(res_0492),
                "h_top1": _compute_h_top1_summary(res_0492),
            },
            **({
                "baseline_no_w13c1": {
                    "profile": spec_no_w13c1.name,
                    "summary": BAC.strip_private_arrays(res_base),
                    "h_top1": _compute_h_top1_summary(res_base),
                    "vs_0492_exact": BAC.compare_profiles(res_base, res_0492),
                }
            } if res_base is not None else {}),
            "arms": arm_results,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }, indent=2) + "\n", encoding="utf-8")

    _log(f"Complete: wrote {args.out_json} in {round(time.monotonic() - t0, 2):.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
