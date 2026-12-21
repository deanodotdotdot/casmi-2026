"""Wave 14 T08: Single locked confirmation read on `boardsim_ac --split sealed_1_3`.

STRICT LOCK POLICY:
  - Run AT MOST ONCE on the single locked OOF winner (`mol_top1_pubchem`, `w_base=0.015`, `w_pub=0.25`, `h1_frac=0.25`).
  - Requires explicit `--sealed-confirm-locked` CLI flag (forwarded to `boardsim_ac_data.validate_split_lock`).
  - ZERO CASMI reads (`casmi_files_read == 0`).
  - Evaluates the locked winner through `conditional_blend.blend_from_raw_w13c1`
    (shortlist-only `argmax(base_score)`). Note for T33: `boardsim_ac.py`'s existing
    native `mol_top1_pubchem` branch inspects `argmax(tot_base)` over all candidates
    rather than shortlist-only, so T33 should wire `conditional_blend.py` consistently.
"""
from __future__ import annotations

import argparse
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

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import (  # noqa: E402
    DEFAULT_H1_FRAC,
    DEFAULT_W_BASE,
    blend_from_raw_w13c1,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "boardsim_sealed_1_3_locked.json"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _format_cmp(cmp: dict[str, Any]) -> dict[str, Any]:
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Locked single read of T08 winner on boardsim_ac sealed_1_3.")
    ap.add_argument("--mode", default="mol_top1_pubchem")
    ap.add_argument("--w-base", type=float, default=DEFAULT_W_BASE)
    ap.add_argument("--w-pub", type=float, default=0.25)
    ap.add_argument("--h1-frac", type=float, default=DEFAULT_H1_FRAC)
    ap.add_argument("--sealed-confirm-locked", action="store_true", default=False)
    args = ap.parse_args(argv)

    BAD.validate_split_lock("sealed_1_3", sealed_confirm_locked=bool(args.sealed_confirm_locked))

    t0 = time.monotonic()
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_sealed = BAD.filter_manifest_by_split(
        manifest_full, split="sealed_1_3", sealed_confirm_locked=bool(args.sealed_confirm_locked)
    )
    boards = BAC.sample_virtual_boards(manifest_sealed, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(manifest_sealed, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True)
    bdn_pairs: dict[str, Any] = {}

    spec_w015 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_w000 = replace(
        spec_w015,
        name="base_no_w13c1",
        subformula_ranker_weight=0.0,
        subformula_ranker_conditional_mode=None,
        subformula_ranker_conditional_weight=None,
    )

    _log("=== Running SINGLE LOCKED confirmation on boardsim_ac --split sealed_1_3 (20 x 400) ===")
    res_w000 = BAC.evaluate_profile_across_boards(bctx, boards, spec_w000, precomputed_bdn_pairs=bdn_pairs)
    res_w015 = BAC.evaluate_profile_across_boards(bctx, boards, spec_w015, precomputed_bdn_pairs=bdn_pairs)

    max_err = 0.0
    orig_prepare = BAC._prepare_molecule_stage1_stage2

    def _wrapped_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs):
        nonlocal max_err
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
            mode=args.mode,
            w_base=args.w_base,
            w_pub=args.w_pub,
            h1_frac=args.h1_frac,
        )
        err = float(binfo["max_abs_std_ratio_err"])
        if err > max_err:
            max_err = err
        delta_sl = sp_new_sl - sp_old_sl
        sp_all[sl_idx] = sp_new_sl
        tot_b[sl_idx] = tot_b[sl_idx] + delta_sl
        df["sp_all"] = sp_all
        df["tot_base"] = tot_b
        df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        return df, excl

    winner_name = f"{args.mode}_w{int(round(args.w_pub * 1000)):03d}"
    BAC._prepare_molecule_stage1_stage2 = _wrapped_prepare
    try:
        res_win = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_w000, name=winner_name), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prepare

    cmp_000 = BAC.compare_profiles(res_win, res_w000, n_boot=2000)
    cmp_015 = BAC.compare_profiles(res_win, res_w015, n_boot=2000)
    cmp_ship = BAC.compare_profiles(res_w015, res_w000, n_boot=2000)

    ov0 = cmp_000["overall"]
    s0 = cmp_000["by_stratum"]
    ov15 = cmp_015["overall"]
    s15 = cmp_015["by_stratum"]
    _log(
        f"  [sealed_1_3] {winner_name} err={max_err:.2e} | "
        f"vs_0: ov={ov0['delta']:+.5f} [{ov0['ci_lo']:+.5f},{ov0['ci_hi']:+.5f}] "
        f"C1={s0['Class1_twins']['delta']:+.5f} C2A={s0['Class2A_coconut']['delta']:+.5f} "
        f"C2B={s0['Class2B_unannot']['delta']:+.5f} [{s0['Class2B_unannot']['ci_lo']:+.5f},{s0['Class2B_unannot']['ci_hi']:+.5f}]"
    )
    _log(
        f"  [sealed_1_3] {winner_name} vs_w015: "
        f"ov={ov15['delta']:+.5f} [{ov15['ci_lo']:+.5f},{ov15['ci_hi']:+.5f}] "
        f"C1={s15['Class1_twins']['delta']:+.5f} C2A={s15['Class2A_coconut']['delta']:+.5f} "
        f"C2B={s15['Class2B_unannot']['delta']:+.5f} [{s15['Class2B_unannot']['ci_lo']:+.5f},{s15['Class2B_unannot']['ci_hi']:+.5f}]"
    )

    payload = {
        "casmi_files_read": 0,
        "split": "sealed_1_3",
        "sealed_confirm_locked": True,
        "split_summary": BAD.split_summary(manifest_full),
        "n_boards": 20,
        "board_size": 400,
        "base_profile": spec_w015.name,
        "unsupported_knobs": list(spec_w015.unsupported_knobs),
        "locked_winner": {
            "name": winner_name,
            "mode": args.mode,
            "w_base": args.w_base,
            "w_pub": args.w_pub,
            "h1_frac": args.h1_frac,
            "max_abs_std_ratio_err": max_err,
        },
        "base_no_w13c1": {
            "mean_mrr": round(float(res_w000["mean_mrr"]), 6),
            "per_stratum": {k: round(float(v), 6) for k, v in res_w000["per_stratum"].items()},
        },
        "shipped_w015": {
            "mean_mrr": round(float(res_w015["mean_mrr"]), 6),
            "per_stratum": {k: round(float(v), 6) for k, v in res_w015["per_stratum"].items()},
            "vs_no_w13c1": _format_cmp(cmp_ship),
        },
        "winner": {
            "mean_mrr": round(float(res_win["mean_mrr"]), 6),
            "per_stratum": {k: round(float(v), 6) for k, v in res_win["per_stratum"].items()},
            "vs_no_w13c1": _format_cmp(cmp_000),
            "vs_shipped_w015": _format_cmp(cmp_015),
        },
        "wall_seconds": round(time.monotonic() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved sealed_1_3 locked confirmation -> {OUT_JSON} ({payload['wall_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
