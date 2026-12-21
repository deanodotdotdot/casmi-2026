"""Wave 14-4 T28: Single Locked Confirmation Read on `boardsim_ac --split sealed_1_3`.

STRICT LOCK POLICY:
  - Run AT MOST ONCE AFTER fresh read-only `rev-t28-presealed PASS` and coordinator authorization.
  - Evaluates ONLY the single locked dev_2_3 + dev04 winner:
      `ens2_AB_last` (`seedA` shipped `w13c1_subformula_v2_last.pt` + `seedB` ep 28 `w13c1_v2_seedB/last.pt`),
      per-query shortlist z-score calibrated (`calibrate_and_average_ensemble_scores`),
      blended under T08 (`mode="mol_top1_pubchem"`, `w_base=0.020`, `w_pub=0.35`, `h1_frac=0.25`,
      exact `stdR == 1.0`, `0%` prior shrinkage).
  - Compares `ens2_AB_last` paired against BOTH `w=0` (no W13-C1) AND `seedA_t07` (1-seed T07+T08),
    reporting `default`, `m6_joint`, and `m6_sub1_calibrated` (`w_C2B=0.1321`) expected-board-MRR deltas.
  - Requires explicit `--sealed-confirm-locked` CLI flag (forwarded to `boardsim_ac_data.validate_split_lock`).
  - ZERO CASMI reads (`casmi_files_read == 0`).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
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

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import (  # noqa: E402
    DEFAULT_H1_FRAC,
    apply_conditional_variance_locked_blend,
)
from pipeline.subformula_ranker.ensemble_scorer import (  # noqa: E402
    calibrate_and_average_ensemble_scores,
)

SEEDA_T07_PQ: Path = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
SEEDB_LAST_T07_PQ: Path = OUT / "w14_t28_w13c1_3seed" / "w13c1_v2_seedB_last_dev04_t07.parquet"
OUT_JSON_DEFAULT: Path = Path(__file__).resolve().parent / "boardsim_sealed_1_3_locked.json"

LOCKED_SEEDA_T07_SHA256: str = "7acc6051d11ce583ec6cf731badcf84272a8463b7be792c533594ad6384fa235"
LOCKED_SEEDB_LAST_SHA256: str = "bc8734215df72d5b503be2eb8cd6091de4f66b46717798db86234200c08eb84a"
LOCKED_W_BASE: float = 0.020
LOCKED_W_PUB: float = 0.35
LOCKED_H1_FRAC: float = DEFAULT_H1_FRAC


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _format_cmp(cmp: Mapping[str, Any]) -> dict[str, Any]:
    ov = cmp["overall"]
    by_s = cmp["by_stratum"]
    expected = {
        pname: round(sum(float(w) * float(by_s[s]["delta"]) for s, w in pweights.items()), 6)
        for pname, pweights in BAC.BOARD_WEIGHT_PRESETS.items()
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


def _load_lookup(pq_paths: Sequence[Path]) -> dict[tuple[str, str], dict[str, tuple[list[float], list[float]]]]:
    dfs = []
    for p in pq_paths:
        df = pd.read_parquet(p, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"])
        DC.assert_no_casmi(df["dataset"].astype(str).unique().tolist())
        dfs.append(df)
    lookup: dict[tuple[str, str], dict[str, tuple[list[float], list[float]]]] = {}
    n_k = len(dfs)
    for k, df in enumerate(dfs):
        for row in df.itertuples(index=False):
            mk = (str(row.dataset), str(row.molecule_id))
            key = str(row.key)
            d_m = lookup.setdefault(mk, {})
            if key not in d_m:
                d_m[key] = ([float("nan")] * n_k, [float("nan")] * n_k)
            d_m[key][0][k] = float(row.h2)
            d_m[key][1][k] = float(row.h1_bce)
    return lookup


def _eval_lookup_on_boards(
    bctx: Any,
    boards: Any,
    spec_w000: Any,
    bdn_pairs: dict[str, Any],
    *,
    arm_name: str,
    lookup: Mapping[tuple[str, str], Mapping[str, tuple[list[float], list[float]]]],
    n_seeds: int,
    w_base: float,
    w_pub: float,
    h1_frac: float,
) -> tuple[Any, float]:
    max_err = 0.0
    orig_prepare = BAC._prepare_molecule_stage1_stage2

    def _wrapped_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs):
        nonlocal max_err
        df, excl = orig_prepare(c_ctx, ds, mid, stratum, sp_spec, **kwargs)
        mol_map = lookup.get((str(ds), str(mid)))
        if df.empty or not mol_map:
            return df, excl
        sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) < 2:
            return df, excl
        keys_sl = df["key"].astype(str).to_numpy()[sl_idx]
        per_k_sl = []
        for k in range(n_seeds):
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
        max_err = max(max_err, float(binfo["max_abs_std_ratio_err"]))
        delta_sl = sp_new_sl - sp_old_sl
        sp_all[sl_idx] = sp_new_sl
        tot_b[sl_idx] = tot_b[sl_idx] + delta_sl
        df["sp_all"] = sp_all
        df["tot_base"] = tot_b
        df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        return df, excl

    BAC._prepare_molecule_stage1_stage2 = _wrapped_prepare
    try:
        res = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_w000, name=arm_name), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prepare
    return res, max_err


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T28 single locked confirmation read on boardsim_ac sealed_1_3")
    ap.add_argument("--seedA-pq", type=Path, default=SEEDA_T07_PQ)
    ap.add_argument("--seedB-pq", type=Path, default=SEEDB_LAST_T07_PQ)
    ap.add_argument("--w-base", type=float, default=0.020)
    ap.add_argument("--w-pub", type=float, default=0.35)
    ap.add_argument("--h1-frac", type=float, default=DEFAULT_H1_FRAC)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    ap.add_argument("--sealed-confirm-locked", action="store_true", default=False)
    args = ap.parse_args(list(argv) if argv is not None else None)

    BAD.validate_split_lock("sealed_1_3", sealed_confirm_locked=bool(args.sealed_confirm_locked))

    # Strict single-read & locked-hyperparameter guards for sealed_1_3
    if args.out_json.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing locked sealed_1_3 output: {args.out_json}"
        )
    if (
        abs(float(args.w_base) - LOCKED_W_BASE) > 1e-12
        or abs(float(args.w_pub) - LOCKED_W_PUB) > 1e-12
        or abs(float(args.h1_frac) - LOCKED_H1_FRAC) > 1e-12
    ):
        raise ValueError(
            f"Locked sealed_1_3 read requires exact locked weights "
            f"(w_base={LOCKED_W_BASE}, w_pub={LOCKED_W_PUB}, h1_frac={LOCKED_H1_FRAC}), "
            f"got ({args.w_base}, {args.w_pub}, {args.h1_frac})"
        )
    if args.seedA_pq.resolve() != SEEDA_T07_PQ.resolve() or args.seedB_pq.resolve() != SEEDB_LAST_T07_PQ.resolve():
        raise ValueError(
            "Locked sealed_1_3 read refuses non-default input score parquet paths."
        )
    sha_a = _sha256_file(args.seedA_pq)
    sha_b = _sha256_file(args.seedB_pq)
    if sha_a != LOCKED_SEEDA_T07_SHA256:
        raise ValueError(f"seedA T07 parquet SHA-256 mismatch: {sha_a} != {LOCKED_SEEDA_T07_SHA256}")
    if sha_b != LOCKED_SEEDB_LAST_SHA256:
        raise ValueError(f"seedB last parquet SHA-256 mismatch: {sha_b} != {LOCKED_SEEDB_LAST_SHA256}")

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

    lk_1seed = _load_lookup([args.seedA_pq])
    res_1seed, err_1seed = _eval_lookup_on_boards(
        bctx, boards, spec_w000, bdn_pairs,
        arm_name="seedA_t07_t08", lookup=lk_1seed, n_seeds=1,
        w_base=args.w_base, w_pub=args.w_pub, h1_frac=args.h1_frac,
    )

    lk_2seed = _load_lookup([args.seedA_pq, args.seedB_pq])
    res_2seed, err_2seed = _eval_lookup_on_boards(
        bctx, boards, spec_w000, bdn_pairs,
        arm_name="ens2_AB_last_t08", lookup=lk_2seed, n_seeds=2,
        w_base=args.w_base, w_pub=args.w_pub, h1_frac=args.h1_frac,
    )

    out = {
        "schema": "w14_t28_sealed_1_3_locked/v1",
        "split": "sealed_1_3",
        "locked_arm": "ens2_AB_last",
        "mode": "mol_top1_pubchem",
        "w_base": float(args.w_base),
        "w_pub": float(args.w_pub),
        "h1_frac": float(args.h1_frac),
        "casmi_files_read": 0,
        "max_abs_std_ratio_err_1seed": err_1seed,
        "max_abs_std_ratio_err_2seed": err_2seed,
        "ens2_vs_base_no_w13c1": _format_cmp(BAC.compare_profiles(res_2seed, res_w000)),
        "ens2_vs_seedA_t07_t08": _format_cmp(BAC.compare_profiles(res_2seed, res_1seed)),
        "seedA_t07_t08_vs_base_no_w13c1": _format_cmp(BAC.compare_profiles(res_1seed, res_w000)),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _log(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
