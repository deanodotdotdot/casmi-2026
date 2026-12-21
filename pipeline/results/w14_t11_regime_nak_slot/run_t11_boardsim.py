"""Evaluate Wave 14-1 T11 spectrum-only W13-C1 regime routing on `boardsim_ac` (`dev_2_3` or ONE locked `sealed_1_3`).

HARD INVARIANTS:
  - 0 CU, local CPU only, ZERO CASMI reads (`casmi_files_read = 0`).
  - Does NOT modify `pipeline/evaluation/boardsim_ac.py` (uses a clean local wrapper around
    `_prepare_molecule_stage1_stage2` that delegates to `scv2.apply_regime_subformula_blend`
    with exact `stdR == 1.000000` variance lock and raw-h2/h1_bce shortlist z-scoring).
  - Enforces `BAD.validate_split_lock(split, sealed_confirm_locked=...)` so `sealed_1_3` can only
    be read explicitly once on the final locked config.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.evaluation import boardsim_ac as BA  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
BASE_PROFILE = ROOT / "pipeline" / "profiles" / "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1.json"


def _eval_with_regime_weights(
    ctx: BA.BoardSimContext,
    boards: list[Any],
    base_spec: BA.ProfileSpec,
    *,
    name: str,
    regime_weights: Mapping[str, float] | None,
    regime_h1_frac: Mapping[str, float] | None = None,
    default_weight: float = 0.015,
    default_h1_frac: float = 0.25,
    bdn_pairs: dict[str, Any],
) -> dict[str, Any]:
    """Run `boardsim_ac.evaluate_profile_across_boards` with `scv2.apply_regime_subformula_blend`."""
    orig_fn = BA._prepare_molecule_stage1_stage2
    spec_zero_sf = replace(base_spec, name=name, subformula_ranker_weight=0.0)
    max_err_box = [0.0]
    n_mg_blended = [0]

    def _wrapped(ctx_i, ds, mid, stratum, spec_i, *, tau_cluster=0.72, same_murcko_dmw_da=100.0, diag_out=None):
        df, excl = orig_fn(
            ctx_i,
            ds,
            mid,
            stratum,
            spec_i,
            tau_cluster=tau_cluster,
            same_murcko_dmw_da=same_murcko_dmw_da,
            diag_out=diag_out,
        )
        ablation = str(spec_i.ablation_mode or "none").strip().lower()
        if (
            not df.empty
            and ablation != "prior_only"
            and "w13c1_h2" in df.columns
            and "w13c1_h1_bce" in df.columns
            and (default_weight > 0.0 or regime_weights is not None)
        ):
            sl_mask = df["in_shortlist"].to_numpy(dtype=bool)
            if int(sl_mask.sum()) >= 2:
                sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
                h2_sl = df["w13c1_h2"].to_numpy(dtype=np.float64)[sl_mask]
                h1_sl = df["w13c1_h1_bce"].to_numpy(dtype=np.float64)[sl_mask]
                if np.isfinite(h2_sl).any() or np.isfinite(h1_sl).any():
                    mol_z = np.zeros(int(sl_mask.sum()), dtype=np.int64)
                    gl_sl = df["glacier_v2"].to_numpy(dtype=np.float64)[sl_mask] if "glacier_v2" in df.columns else None
                    mg_mask = scv2.detect_missing_glacier_molecules(gl_sl, mol_z, 1)
                    regime = str(ctx_i.mol_info[(ds, mid)].get("regime", "pos_mh"))
                    sp_old_sl = sp_all[sl_mask].copy()
                    sp_new, binfo = scv2.apply_regime_subformula_blend(
                        sp_old_sl,
                        h2_sl,
                        h1_sl,
                        mol_z,
                        1,
                        [regime],
                        missing_glacier_mask=mg_mask,
                        regime_subformula_weights=regime_weights,
                        regime_subformula_h1_frac=regime_h1_frac,
                        default_weight=default_weight,
                        default_h1_frac=default_h1_frac,
                    )
                    err = float(binfo.get("max_abs_std_ratio_err", 0.0))
                    if err > max_err_box[0]:
                        max_err_box[0] = err
                    if binfo.get("blended_by_slot", {}).get("missing_glacier", 0) > 0:
                        n_mg_blended[0] += 1
                    sp_delta = sp_new - sp_old_sl
                    sp_all[sl_mask] = sp_new
                    f_arr = df["formula"].to_numpy(dtype=np.float64)
                    tot_arr_m = df["tot_base"].to_numpy(dtype=np.float64).copy()
                    tot_arr_m[sl_mask] = tot_arr_m[sl_mask] + sp_delta
                    df["sp_all"] = sp_all
                    df["sp_plus_f"] = sp_all + f_arr
                    df["tot_base"] = tot_arr_m
                    if diag_out is not None:
                        diag_out["w13c1_max_abs_std_ratio_err"] = max(
                            float(diag_out.get("w13c1_max_abs_std_ratio_err", 0.0)), err
                        )
        return df, excl

    BA._prepare_molecule_stage1_stage2 = _wrapped
    try:
        res = BA.evaluate_profile_across_boards(ctx, boards, spec_zero_sf, precomputed_bdn_pairs=bdn_pairs)
    finally:
        BA._prepare_molecule_stage1_stage2 = orig_fn
    res["t11_max_abs_std_ratio_err"] = max_err_box[0]
    res["t11_missing_glacier_blended_evals"] = n_mg_blended[0]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=BAD.VALID_SPLITS, default="dev_2_3")
    ap.add_argument("--sealed-confirm-locked", action="store_true")
    ap.add_argument("--weights", type=str, default="0.20,0.25,0.30", help="Comma-separated missing_glacier weights")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    BAD.validate_split_lock(args.split, sealed_confirm_locked=bool(args.sealed_confirm_locked))
    base_spec = BA.profile_spec_from_json(BASE_PROFILE)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(
        manifest_full, split=args.split, sealed_confirm_locked=bool(args.sealed_confirm_locked)
    )
    boards = BA.sample_virtual_boards(
        manifest_df, n_boards=BA.DEFAULT_N_BOARDS, board_size=BA.DEFAULT_BOARD_SIZE, base_seed=BA.BASE_SEED
    )
    ctx = BA.BoardSimContext(manifest_df)
    bdn_pairs: dict[str, Any] = {}

    print(f"[T11 boardsim] split={args.split} ({len(manifest_df)} mols, {len(boards)} boards)", flush=True)
    # Shipped baseline (w=0.015 uniform)
    res_shipped = _eval_with_regime_weights(
        ctx, boards, base_spec, name="shipped_w015", regime_weights=None, default_weight=0.015, bdn_pairs=bdn_pairs
    )
    # No-W13-C1 baseline (w=0.0)
    res_now13 = _eval_with_regime_weights(
        ctx, boards, base_spec, name="no_w13c1", regime_weights=None, default_weight=0.0, bdn_pairs=bdn_pairs
    )

    cands_out: dict[str, Any] = {}
    for w_str in args.weights.split(","):
        w_val = float(w_str.strip())
        tag = f"missing_glacier_w{w_val:.2f}"
        print(f"[T11 boardsim] Evaluating {tag}...", flush=True)
        res_c = _eval_with_regime_weights(
            ctx,
            boards,
            base_spec,
            name=tag,
            regime_weights={"missing_glacier": w_val},
            default_weight=0.015,
            bdn_pairs=bdn_pairs,
        )
        assert float(res_c["t11_max_abs_std_ratio_err"]) < 1e-8
        cmp_ship = BA.compare_profiles(res_c, res_shipped, n_boot=5000, seed=BA.BASE_SEED)
        cmp_base = BA.compare_profiles(res_c, res_now13, n_boot=5000, seed=BA.BASE_SEED)
        cands_out[tag] = {
            "missing_glacier_weight": w_val,
            "default_weight": 0.015,
            "default_h1_frac": 0.25,
            "max_abs_std_ratio_err": float(res_c["t11_max_abs_std_ratio_err"]),
            "missing_glacier_blended_evals": int(res_c["t11_missing_glacier_blended_evals"]),
            "profile": BA.strip_private_arrays(res_c),
            "vs_shipped_w015": cmp_ship,
            "vs_no_w13c1": cmp_base,
        }
        ov_s = cmp_ship["overall"]
        print(
            f"  {tag} vs shipped: overall={ov_s['delta']:+.5f} [{ov_s['ci_lo']:+.5f}, {ov_s['ci_hi']:+.5f}] "
            f"(mg_evals={res_c['t11_missing_glacier_blended_evals']}, stdErr={res_c['t11_max_abs_std_ratio_err']:.2e})",
            flush=True,
        )

    out = {
        "schema": "w14_t11_boardsim/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "casmi_files_read": 0,
        "split": args.split,
        "split_summary": BAD.split_summary(manifest_full),
        "shipped_w015": BA.strip_private_arrays(res_shipped),
        "no_w13c1": BA.strip_private_arrays(res_now13),
        "shipped_vs_no_w13c1": BA.compare_profiles(res_shipped, res_now13, n_boot=5000, seed=BA.BASE_SEED),
        "candidates": cands_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[T11 boardsim] Wrote {args.out_json} in {out['wall_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
