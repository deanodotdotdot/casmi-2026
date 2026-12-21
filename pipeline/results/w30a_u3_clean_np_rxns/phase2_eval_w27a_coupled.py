#!/usr/bin/env python3
"""Wave 30A Phase 2 — Step 3: `w27a`-Coupled & Legacy `w26c`-Coupled `boardsim_ac dev_2_3`
Evaluation (`n_boot = 10,000`, `0` CASMI reads, `0` `sealed_1_3` reads, `0` Tier-2 parents).

Evaluates BOTH `U3_C4_B1_A4` (939 rxns, 100% 1-step) AND `U3_B2_bio` (277 pure-biogenic rxns,
100% 1-step) directly atop merged `w24b + w27a` (`C1_centered_3a_only` + `t0_gf05` + `gap_p2`) on
BOTH `base_0501` (live `0.508` champion, NO `w22b` — PRIMARY!) AND `base_0501_w22b` across ALL 4
`w27a` modes (`flag`, `frnt`, `t275`, `k1`) under:
  (a) `w27a`'s exact frozen `V2_U2_C1_STAGE2_WEIGHTS` (0 code changes — pure `rxn_logodds.json` swap!),
  (b) strict nested 5-fold OOF refit of the 21 non-negative `C1` weights on each `U3` pool,
PLUS legacy `w26c` (`sufmax_t30`, `sufmax_t20`, `sufmax_k1` — fixed & strict nested OOF)!

First hard-asserts 28/28 exact 5-decimal-place (`<= 1e-5`) baseline parity on `w24b_u2` against
shipped `w24b + w27a` (16 targets) AND `w24b + w26c` (12 targets) across BOTH `base_0501` and
`base_0501_w22b`. Supports `--dry-run-synthetic` for 0-CU end-to-end verification before Colab.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w24b_u2_tier01_rxns import phase2_eval_coupled_boardsim as W24B_E  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_diagnostics as P2D  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_coupled_boardsim as P2E  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_w27a_coupling as W27C  # noqa: E402
from pipeline.results.w30a_u3_clean_np_rxns import phase2_build_delta_pack as P2B  # noqa: E402
from pipeline.results.w30a_u3_clean_np_rxns import phase2_colab_score_delta as P2S  # noqa: E402

WORK_DIR = OUT / "w30a_u3_clean_np_rxns"
PACK_DIR = WORK_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_MANIFEST = RES_DIR / "phase2_cache_manifest.json"

# Exact 5-decimal-place shipped baseline targets on `w24b_u2`
EXPECTED_W27A: dict[str, dict[str, tuple[float, float]]] = {
    "base_0501": {
        "v2_u2_c1_sufmax2_flag": (0.51512, 0.51519),
        "v2_u2_c1_sufmax2_frnt": (0.51512, 0.51548),
        "v2_u2_c1_sufmax2_t275": (0.51556, 0.51562),
        "v2_u2_c1_sufmax2_k1":   (0.51061, 0.51067),
    },
    "base_0501_w22b": {
        "v2_u2_c1_sufmax2_flag": (0.51930, 0.51936),
        "v2_u2_c1_sufmax2_frnt": (0.51930, 0.51965),
        "v2_u2_c1_sufmax2_t275": (0.51973, 0.51980),
        "v2_u2_c1_sufmax2_k1":   (0.51478, 0.51485),
    },
}

EXPECTED_W26C: dict[str, dict[str, float]] = {
    "base_0501": {
        "sufmax_k1_fixed": 0.50988,
        "sufmax_k1_nested_oof": 0.50968,
        "sufmax_t30_fixed": 0.51205,
        "sufmax_t30_nested_oof": 0.51185,
        "sufmax_t20_fixed": 0.51268,
        "sufmax_t20_nested_oof": 0.51248,
    },
    "base_0501_w22b": {
        "sufmax_k1_fixed": 0.51405,
        "sufmax_k1_nested_oof": 0.51385,
        "sufmax_t30_fixed": 0.51623,
        "sufmax_t30_nested_oof": 0.51603,
        "sufmax_t20_fixed": 0.51686,
        "sufmax_t20_nested_oof": 0.51666,
    },
}

LEGACY_W26C_MODES: tuple[str, ...] = (
    "sufmax_t30_fixed",
    "sufmax_t20_fixed",
    "sufmax_k1_fixed",
    "sufmax_t30_nested_oof",
    "sufmax_t20_nested_oof",
    "sufmax_k1_nested_oof",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _make_hybrid_synthetic_neural_for_champion(
    full_union: pd.DataFrame,
    ref_pw: pd.DataFrame,
    src_caches: list[pd.DataFrame],
    cand_df: pd.DataFrame,
    *,
    tag_prefix: str,
    seed: int,
) -> pd.DataFrame:
    """0-CU dry-run synthetic neural table reusing REAL verified 5-cache scores on cached rows
    and deterministic finite synthetic values on net-new rows (exact 43-column `w24b` schema)."""
    key_cols = ["dataset", "molecule_id", "smiles"]
    in_base_c, in_3a_c, in_3b_c = f"in_{tag_prefix}_base", f"in_{tag_prefix}_3a", f"in_{tag_prefix}_3b"
    sub = full_union[
        full_union[in_base_c].astype(bool) | full_union[in_3a_c].astype(bool) | full_union[in_3b_c].astype(bool)
    ].copy().sort_values(["mol_idx", "comp_key", "smiles"], kind="mergesort").reset_index(drop=True)
    sub["cand_row_idx"] = np.arange(len(sub), dtype=np.int32)
    sub["in_base"] = sub[in_base_c].astype(bool)
    sub["in_3a"] = sub[in_3a_c].astype(bool)
    sub["in_3b"] = sub[in_3b_c].astype(bool)
    sub["needs_anacross_3a_gpu"] = sub["in_3a"].astype(bool)
    sub["needs_anacross_3b_gpu"] = sub["in_3b"].astype(bool)
    sub["anacross_3a_miss"] = sub["in_3a"].astype(bool) & (~sub["has_cached_anacross_3a"].astype(bool))
    sub["anacross_3b_miss"] = sub["in_3b"].astype(bool) & (~sub["has_cached_anacross_3b"].astype(bool))
    sub["anacross_3a_only_backfill"] = sub["in_pw_cache"].astype(bool) & sub["anacross_3a_miss"]
    sub["anacross_3b_only_backfill"] = sub["in_pw_cache"].astype(bool) & sub["anacross_3b_miss"]

    meta_u = cand_df.drop_duplicates(key_cols, keep="first")[key_cols + ["raw_ens4", "raw_h1", "is_answer"]]
    df = sub.merge(meta_u, on=key_cols, how="left", validate="one_to_one").merge(
        ref_pw[key_cols + list(P2S.POINTWISE_COLS)], on=key_cols, how="left", validate="one_to_one"
    )

    a3a_map: dict[tuple[str, str, str], float] = {}
    a3b_map: dict[tuple[str, str, str], float] = {}
    for src_df in src_caches:
        m3a = src_df["in_3a"].astype(bool) & np.isfinite(src_df["anacross_3a"].to_numpy(dtype=np.float64))
        for r in src_df.loc[m3a, ["dataset", "molecule_id", "smiles", "anacross_3a"]].itertuples(index=False):
            a3a_map[(str(r.dataset), str(r.molecule_id), str(r.smiles))] = float(r.anacross_3a)
        m3b = src_df["in_3b"].astype(bool) & np.isfinite(src_df["anacross_3b"].to_numpy(dtype=np.float64))
        for r in src_df.loc[m3b, ["dataset", "molecule_id", "smiles", "anacross_3b"]].itertuples(index=False):
            a3b_map[(str(r.dataset), str(r.molecule_id), str(r.smiles))] = float(r.anacross_3b)

    rng = np.random.default_rng(seed)
    miss_pw = ~df["in_pw_cache"].astype(bool).to_numpy()
    n_m = int(miss_pw.sum())
    ans_all = df["is_answer"].fillna(False).to_numpy(dtype=np.float64)
    if n_m > 0:
        ans_m = ans_all[miss_pw]
        e4_m = np.nan_to_num(df.loc[miss_pw, "raw_ens4"].to_numpy(dtype=np.float64), nan=0.35)
        for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B"):
            df.loc[miss_pw, k] = (e4_m + rng.normal(0.0, 0.015, n_m)).astype(np.float32)
        df.loc[miss_pw, "rk_mean"] = np.mean(
            [df.loc[miss_pw, k].to_numpy() for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")], axis=0
        ).astype(np.float32)
        g2 = np.clip(0.25 + 0.35 * ans_m + 0.25 * e4_m + rng.normal(0.0, 0.08, n_m), 0.0, 1.0).astype(np.float32)
        fi = np.clip(0.22 + 0.32 * ans_m + 0.22 * e4_m + rng.normal(0.0, 0.09, n_m), 0.0, 1.0).astype(np.float32)
        df.loc[miss_pw, "g2_hybrid"] = g2
        df.loc[miss_pw, "g2_cos"] = g2
        df.loc[miss_pw, "g2_ent"] = g2
        df.loc[miss_pw, "fiora_hybrid"] = fi
        df.loc[miss_pw, "fiora_entropy"] = fi
        df.loc[miss_pw, "fiora_cosine"] = fi
        df.loc[miss_pw, "fiora_n_spec"] = np.int32(3)
        df.loc[miss_pw, "flare_v1"] = (0.20 + 0.12 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "flare_v2"] = (0.22 + 0.14 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "w13_h2"] = (0.15 + 0.10 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "w13_h1"] = np.nan_to_num(df.loc[miss_pw, "raw_h1"].to_numpy(dtype=np.float32), nan=0.0)

    syn_a3a = (0.50 * ans_all + rng.normal(0.0, 0.4, len(df))).astype(np.float32)
    syn_a3b = (0.25 * ans_all + rng.normal(0.0, 0.4, len(df))).astype(np.float32)
    out_a3a = np.full(len(df), np.nan, dtype=np.float32)
    out_a3b = np.full(len(df), np.nan, dtype=np.float32)
    for i, r in enumerate(df.itertuples(index=False)):
        k = (str(r.dataset), str(r.molecule_id), str(r.smiles))
        if bool(r.in_3a):
            out_a3a[i] = np.float32(a3a_map[k]) if (bool(r.has_cached_anacross_3a) and k in a3a_map) else syn_a3a[i]
        if bool(r.in_3b):
            out_a3b[i] = np.float32(a3b_map[k]) if (bool(r.has_cached_anacross_3b) and k in a3b_map) else syn_a3b[i]
    df["anacross_3a"] = out_a3a
    df["anacross_3b"] = out_a3b
    df["rk_zmean"] = df["rk_mean"].astype(np.float32)
    df["g2_fiora_14"] = (0.86 * df["g2_hybrid"].fillna(0.0) + 0.14 * df["fiora_hybrid"].fillna(0.0)).astype(np.float32)
    df["comb_v2_fiora"] = (
        4.654318 * (
            0.201548 * df["rk_mean"].fillna(0.0) / 0.066721
            + 0.374135 * df["g2_fiora_14"] / 0.113369
            + 0.181710 * df["flare_v1"].fillna(0.0) / 0.045764
            + 0.242607 * df["flare_v2"].fillna(0.0) / 0.039133
        )
    ).astype(np.float32)
    return df[list(P2S.W24B_EXACT_SCHEMA_COLS)].copy()


def _check_keep_gates_entry(entry: Mapping[str, Any], vs_key: str) -> dict[str, Any]:
    vs = entry[vs_key]
    st = vs["strata_deltas_vs_w24b_w27a"] if vs_key == "vs_w24b_w27a" else vs["strata_deltas_vs_w24b_w26c"]
    m7_d = float(vs["canon_delta_vs_w24b_w27a"] if vs_key == "vs_w24b_w27a" else vs["canon_delta_vs_w24b_w26c"])
    m7_ci = vs["canon_ci95_vs_w24b_w27a"] if vs_key == "vs_w24b_w27a" else vs["canon_ci95_vs_w24b_w26c"]
    ev_d = float(vs["enveda_delta_vs_w24b_w27a"] if vs_key == "vs_w24b_w27a" else vs["enveda_delta_vs_w24b_w26c"])
    tb_d = float(vs["timsbench_delta_vs_w24b_w27a"] if vs_key == "vs_w24b_w27a" else vs["timsbench_delta_vs_w24b_w26c"])
    np3a_d = float(vs["np3a_pooled_ci_vs_w24b_w27a"]["delta"] if vs_key == "vs_w24b_w27a" else vs["np3a_pooled_ci_vs_w24b_w26c"]["delta"])
    np3b_d = float(vs["np3b_pooled_ci_vs_w24b_w27a"]["delta"] if vs_key == "vs_w24b_w27a" else vs["np3b_pooled_ci_vs_w24b_w26c"]["delta"])
    gates = {
        "canon_m7_positive": bool(m7_d > 0.0),
        "canon_m7_ci_wholly_positive": bool(float(m7_ci[0]) > 0.0),
        "np3a_positive": bool(np3a_d > 0.0),
        "np3b_positive": bool(np3b_d > 0.0),
        "enveda_no_harm": bool(ev_d >= -0.0002),
        "timsbench_no_harm": bool(tb_d >= -0.0002),
        "class1_no_harm": bool(float(st["Class1_twins"]) >= -0.0002),
        "class2b_no_harm": bool(float(st["Class2B_unannot"]) >= -0.0002),
        "h_top1_zero": bool(int(entry["h_top1_count"]) == 0),
    }
    gates["all_non_ci_gates_pass"] = all(v for k, v in gates.items() if k != "canon_m7_ci_wholly_positive")
    gates["all_strict_gates_pass"] = all(v for k, v in gates.items() if k not in ("all_non_ci_gates_pass", "all_strict_gates_pass"))
    return gates


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--c4-neural-parquet", type=Path, default=WORK_DIR / "top25_U3_C4_B1_A4_neural_scores_dev23.parquet")
    ap.add_argument("--b2-neural-parquet", type=Path, default=WORK_DIR / "top25_U3_B2_bio_neural_scores_dev23.parquet")
    ap.add_argument("--dry-run-synthetic", action="store_true", default=False)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    assert tuple(MV.V2_U2_C1_STAGE2_WEIGHTS) == tuple(W27C.W27A_C1_WEIGHTS), "W27A frozen weights drifted from mass_vnp.py!"
    assert tuple(MV.V2_U2_C1_STAGE2_SCALES) == tuple(W27C.W27A_C1_SCALES), "W27A scales drifted from mass_vnp.py!"

    manifest = P2B.load_cache_manifest(args.cache_manifest)
    queries_df = pd.read_parquet(P2B.verify_manifest_file(manifest, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}
    final_slice_ov = P2B._check_zero_final_slice_overlap(queries_df)
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    w24b_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w24b_top25_u2"))
    w24b_neural_raw = pd.read_parquet(P2B.verify_manifest_file(manifest, "w24b_neural_cache"))
    c4_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w30a_top25_c4"))
    b2_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w30a_top25_b2"))

    if args.dry_run_synthetic:
        log("[DRY-RUN SYNTHETIC] Reusing REAL 5-cache scores on cached rows + synthetic on net-new (0 CU)...")
        ref_pw, _ = P2S._load_verified_pointwise_reference(args.cache_manifest)
        full_union = pd.read_parquet(PACK_DIR / "full_union_top25_pairs.parquet")
        src_caches = [
            pd.read_parquet(P2B.verify_manifest_file(manifest, mkey))
            for _cn, mkey in reversed(P2B.CACHE_ORDER)
        ]
        c4_neural_raw = _make_hybrid_synthetic_neural_for_champion(
            full_union, ref_pw, src_caches, c4_top25, tag_prefix="c4", seed=202612131
        )
        b2_neural_raw = _make_hybrid_synthetic_neural_for_champion(
            full_union, ref_pw, src_caches, b2_top25, tag_prefix="b2", seed=202612132
        )
        n_boot = min(200, int(args.n_boot))
        out_p = args.out_json or (WORK_DIR / "phase2_eval_w27a_coupled_dryrun.json")
    else:
        for label, p in (("U3_C4_B1_A4", args.c4_neural_parquet), ("U3_B2_bio", args.b2_neural_parquet)):
            if not p.is_file():
                raise FileNotFoundError(
                    f"Missing merged neural parquet for {label}: {p}. "
                    "Run Colab T4 scoring + --verify-and-merge or pass --dry-run-synthetic."
                )
        c4_neural_raw = pd.read_parquet(args.c4_neural_parquet)
        b2_neural_raw = pd.read_parquet(args.b2_neural_parquet)
        n_boot = int(args.n_boot)
        out_p = args.out_json or (RES_DIR / "phase2_w27a_coupled_report.json")

    log("Building DB anchors + exact W27A Tier-0 DB g2/fiora LUTs...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    db_ch = W27C.build_db_g2_fiora_luts()

    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, anchors, cv2_cfg)
    c4_neural = W20C_E._attach_db_aligned_score(c4_neural_raw, anchors, cv2_cfg)
    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, anchors, cv2_cfg)

    log("Building Wave 27A C1_centered_3a_only 21-feature tables + nested 5-fold OOF refits (w24b, U3_C4_B1_A4, U3_B2_bio)...")
    sub_w24 = W27C.build_c1_feature_tables(w24b_top25, w24b_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    sub_c4 = W27C.build_c1_feature_tables(c4_top25, c4_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    sub_b2 = W27C.build_c1_feature_tables(b2_top25, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")

    fit_w24 = W27C.fit_c1_oof_weights(sub_w24, uniq_folds)
    fit_c4 = W27C.fit_c1_oof_weights(sub_c4, uniq_folds)
    fit_b2 = W27C.fit_c1_oof_weights(sub_b2, uniq_folds)
    for tag_w, fw in (("w24b", fit_w24), ("U3_C4_B1_A4", fit_c4), ("U3_B2_bio", fit_b2)):
        for f_k, w_arr in fw["outer_weights"].items():
            assert bool(np.all(np.asarray(w_arr) >= 0.0)), f"Negative C1 weight in {tag_w}/{f_k}: {w_arr}"

    max_w27a_diff = float(np.max(np.abs(np.round(fit_w24["mean_weights"], 5) - np.asarray(W27C.W27A_C1_WEIGHTS))))
    assert max_w27a_diff <= 1e-5, f"W24B refit C1 weights drifted from shipped W27A_C1_WEIGHTS: {max_w27a_diff}"
    log(f"  W24B C1 refit max_abs_diff vs shipped W27A_C1_WEIGHTS = {max_w27a_diff:.6f} (PASS)")
    log(f"  C4 refit picked_l2={fit_c4['picked_l2']} | B2 refit picked_l2={fit_b2['picked_l2']}")

    luts_c1 = {
        "w24b_frozen": W27C.build_c1_luts(sub_w24, uniq_folds, frozen_weights=W27C.W27A_C1_WEIGHTS),
        "w24b_oof": W27C.build_c1_luts(sub_w24, uniq_folds, weights_by_fold=fit_w24["outer_weights"]),
        "c4_frozen": W27C.build_c1_luts(sub_c4, uniq_folds, frozen_weights=W27C.W27A_C1_WEIGHTS),
        "c4_oof": W27C.build_c1_luts(sub_c4, uniq_folds, weights_by_fold=fit_c4["outer_weights"]),
        "b2_frozen": W27C.build_c1_luts(sub_b2, uniq_folds, frozen_weights=W27C.W27A_C1_WEIGHTS),
        "b2_oof": W27C.build_c1_luts(sub_b2, uniq_folds, weights_by_fold=fit_b2["outer_weights"]),
    }

    log("Building legacy W26C Stage-2 LUTs (`regime_blind_oof`, w >= 0) for w24b, U3_C4_B1_A4, U3_B2_bio...")
    luts_w26c = {
        "w24b_u2": W24B_E._build_u2_luts(w24b_top25, w24b_neural, queries_df, uniq_folds, monotone_tier=False),
        "U3_C4_B1_A4": W24B_E._build_u2_luts(c4_top25, c4_neural, queries_df, uniq_folds, monotone_tier=False),
        "U3_B2_bio": W24B_E._build_u2_luts(b2_top25, b2_neural, queries_df, uniq_folds, monotone_tier=False),
    }

    # Standalone Stage-2 C1 MRR@25 (U3_C4_B1_A4 & U3_B2_bio vs w24b)
    clusters_q = queries_df["cluster_id"].astype(str).to_numpy()
    ssrc = queries_df["stratum_source"].astype(str).to_numpy()
    standalone_c1: dict[str, Any] = {}
    for variant, ref_key, c4_key, b2_key in (
        ("frozen_w27a_weights", "w24b_frozen", "c4_frozen", "b2_frozen"),
        ("oof_refit_c1_weights", "w24b_oof", "c4_oof", "b2_oof"),
    ):
        standalone_c1[variant] = {}
        for cond in ("3a", "3b"):
            v24 = P2D._eval_standalone_vec(queries_df, luts_c1[ref_key], cond)
            standalone_c1[variant][cond] = {}
            for cname, lkey in (("U3_C4_B1_A4", c4_key), ("U3_B2_bio", b2_key)):
                vc = P2D._eval_standalone_vec(queries_df, luts_c1[lkey], cond)
                c_all = P2D.cluster_boot_ci(vc - v24, clusters_q, n_boot=n_boot)
                m_np = ssrc != "gnps_timstof_np_analog"
                c_np = P2D.cluster_boot_ci(vc[m_np] - v24[m_np], clusters_q[m_np], n_boot=n_boot)
                c_all["w24b_mrr25"], c_all["cand_mrr25"] = round(float(v24.mean()), 5), round(float(vc.mean()), 5)
                c_np["w24b_mrr25"], c_np["cand_mrr25"] = round(float(v24[m_np].mean()), 5), round(float(vc[m_np].mean()), 5)
                standalone_c1[variant][cond][cname] = {"all_1175": c_all, "np_637": c_np}
                log(
                    f"  [Standalone C1 | {variant:20s} | {cond} | {cname:11s}] "
                    f"ALL: {c_all['w24b_mrr25']:.5f}->{c_all['cand_mrr25']:.5f} ({c_all['delta']:+.5f} {c_all['ci95']}) | "
                    f"NP637: {c_np['w24b_mrr25']:.5f}->{c_np['cand_mrr25']:.5f} ({c_np['delta']:+.5f} {c_np['ci95']})"
                )

    # Load boardsim_ac + NP-637 for BOTH `base_0501` (PRIMARY) AND `base_0501_w22b`
    bs = json.loads(P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    np_bs = json.loads(P2B.verify_manifest_file(manifest, "np_class3_0501_w22b_cache").read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    q_cl_map = {(str(r.dataset), str(r.molecule_id)): str(r.cluster_id) for r in queries_df.itertuples(index=False)}

    base_data: dict[str, dict[str, Any]] = {}
    for bname in ("base_0501", "base_0501_w22b"):
        arm_rows = bs["arms"][bname]
        base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
        base_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)], dtype=bool)
        db_vec_obs = [
            [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
            for o, r in zip(obs, arm_rows)
        ]
        np_c3 = W19A_E.build_real_np_class3_records(np_bs, bname, key_to_cv2, db_max_cv2)
        for st_key in ("np_3a", "np_3b"):
            for rec in np_c3[st_key]:
                k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
                rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
                rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
                rec["truth_set"] = frozenset(rec["truth_keys"])
        base_data[bname] = {
            "arm_rows": arm_rows,
            "base_mrr": base_mrr,
            "base_r1": base_r1,
            "db_vec_obs": db_vec_obs,
            "np_c3": np_c3,
            "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
            "cl_np3a": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3a"]], dtype=object),
            "cl_np3b": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3b"]], dtype=object),
        }

    # 1. Coupled Wave 27A evaluation + 16/16 exact baseline parity assertions
    results_w27a: dict[str, Any] = {}
    parity_w27a: dict[str, Any] = {}
    keep_gates_w27a: dict[str, Any] = {}
    for bname in ("base_0501", "base_0501_w22b"):
        bd = base_data[bname]
        results_w27a[bname] = {}
        parity_w27a[bname] = {}
        keep_gates_w27a[bname] = {}
        log(f"\n================ Coupled W27A Evaluation on `{bname}` (n_boot={n_boot:,}) ================")
        for mname, prm in W27C.W27A_MODES.items():
            results_w27a[bname][mname] = {}
            keep_gates_w27a[bname][mname] = {}
            ref_prod = W27C.eval_mode_on_base(obs, bd, luts_c1["w24b_frozen"], db_ch, m7_weights, presets, prm, r1_require_1step=False, n_boot=n_boot)
            ref_oof = W27C.eval_mode_on_base(obs, bd, luts_c1["w24b_oof"], db_ch, m7_weights, presets, prm, r1_require_1step=False, n_boot=n_boot)

            exp_prod, exp_oof = EXPECTED_W27A[bname][mname]
            got_prod, got_oof = ref_prod["summary"]["canon_m7"], ref_oof["summary"]["canon_m7"]
            parity_w27a[bname][mname] = {
                "prod_got": got_prod, "prod_exp": exp_prod, "prod_abs_diff": round(abs(got_prod - exp_prod), 6),
                "oof_got": got_oof, "oof_exp": exp_oof, "oof_abs_diff": round(abs(got_oof - exp_oof), 6),
            }
            assert abs(got_prod - exp_prod) <= 1e-5, f"W27A PROD parity mismatch on {bname}/{mname}: {got_prod} vs {exp_prod}"
            assert abs(got_oof - exp_oof) <= 1e-5, f"W27A OOF parity mismatch on {bname}/{mname}: {got_oof} vs {exp_oof}"
            log(f"  [W27A PARITY 0.00000 OK] {bname:14s} | {mname:21s}: PROD={got_prod:.5f} (exp {exp_prod:.5f}), OOF={got_oof:.5f} (exp {exp_oof:.5f}), H1={ref_prod['summary']['h_top1_count']}/{ref_oof['summary']['h_top1_count']}")

            results_w27a[bname][mname]["w24b_w27a_frozen"] = ref_prod["summary"]
            results_w27a[bname][mname]["w24b_w27a_oof"] = ref_oof["summary"]

            eval_grid = (
                ("U3_C4_B1_A4_frozen", "c4_frozen", ref_prod),
                ("U3_C4_B1_A4_oof", "c4_oof", ref_oof),
                ("U3_B2_bio_frozen", "b2_frozen", ref_prod),
                ("U3_B2_bio_oof", "b2_oof", ref_oof),
            )
            for label, lkey, ref_obj in eval_grid:
                ev = W27C.eval_mode_on_base(obs, bd, luts_c1[lkey], db_ch, m7_weights, presets, prm, r1_require_1step=False, n_boot=n_boot)
                vs24 = W20C_E._paired_vs_w19a(ev["_arrays"], ref_obj["_arrays"], obs, bd, m7_weights, n_boot=n_boot)
                res_c = PU._make_bac_result_dict(ev["_arrays"]["cmrr"], obs, profile=label)
                res_r = PU._make_bac_result_dict(ref_obj["_arrays"]["cmrr"], obs, profile="w24b_w27a")
                m6_vs = BAC.compute_expected_board_mrr(res_c, res_r, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
                ci_np3a = P2D.cluster_boot_ci(ev["_arrays"]["np3a"] - ref_obj["_arrays"]["np3a"], bd["cl_np3a"], n_boot=n_boot)
                ci_np3b = P2D.cluster_boot_ci(ev["_arrays"]["np3b"] - ref_obj["_arrays"]["np3b"], bd["cl_np3b"], n_boot=n_boot)
                vs_clean = {
                    **{k.replace("_vs_w19a", "_vs_w24b_w27a"): v for k, v in vs24.items()},
                    "m6_sub1_delta_vs_w24b_w27a": round(float(m6_vs["delta"]), 5),
                    "m6_sub1_ci95_vs_w24b_w27a": [round(float(m6_vs["ci_lo"]), 5), round(float(m6_vs["ci_hi"]), 5)],
                    "np3a_pooled_ci_vs_w24b_w27a": ci_np3a,
                    "np3b_pooled_ci_vs_w24b_w27a": ci_np3b,
                }
                entry = dict(ev["summary"])
                entry["vs_w24b_w27a"] = vs_clean
                gates = _check_keep_gates_entry(entry, "vs_w24b_w27a")
                entry["keep_gates"] = gates
                results_w27a[bname][mname][label] = entry
                keep_gates_w27a[bname][mname][label] = gates
                st = vs_clean["strata_deltas_vs_w24b_w27a"]
                log(
                    f"    {mname:21s} | {label:18s} | m7={entry['canon_m7']:.5f} ({vs_clean['canon_delta_vs_w24b_w27a']:+.5f} {vs_clean['canon_ci95_vs_w24b_w27a']}) "
                    f"m6={vs_clean['m6_sub1_delta_vs_w24b_w27a']:+.5f} H1={entry['h_top1_count']:2d} | "
                    f"Ev={vs_clean['enveda_delta_vs_w24b_w27a']:+.5f} TB={vs_clean['timsbench_delta_vs_w24b_w27a']:+.5f} "
                    f"C1={st['Class1_twins']:+.5f} C2B={st['Class2B_unannot']:+.5f} C3A={st['Class3A_1hop']:+.5f} C3B={st['Class3B_cluster']:+.5f} | "
                    f"NP3A={ci_np3a['delta']:+.5f} NP3B={ci_np3b['delta']:+.5f}"
                )

    # 2. Legacy Wave 26C (`sufmax_t30`, `sufmax_t20`, `sufmax_k1` fixed & nested OOF) + 12/12 exact parity assertions
    results_w26c: dict[str, Any] = {}
    parity_w26c: dict[str, Any] = {}
    for bname in ("base_0501", "base_0501_w22b"):
        bd = base_data[bname]
        results_w26c[bname] = {}
        parity_w26c[bname] = {}
        log(f"\n================ Legacy W26C Sufmax Evaluation on `{bname}` (n_boot={n_boot:,}) ================")
        for pmode in LEGACY_W26C_MODES:
            results_w26c[bname][pmode] = {}
            ref_info = luts_w26c["w24b_u2"]["regime_blind_oof"]
            ref_ev = P2E._eval_sufmax_policy_oof(pmode, obs, bd, ref_info["in_luts"], ref_info["out_luts"], m7_weights, presets, n_boot=n_boot)
            got_m7 = ref_ev["summary"]["canon_m7"]
            exp_m7 = EXPECTED_W26C[bname][pmode]
            parity_w26c[bname][pmode] = {"got": got_m7, "exp": exp_m7, "abs_diff": round(abs(got_m7 - exp_m7), 6)}
            assert abs(got_m7 - exp_m7) <= 1e-5, f"W26C parity mismatch on {bname}/{pmode}: {got_m7} vs {exp_m7}"
            log(f"  [W26C PARITY 0.00000 OK] {bname:14s} | {pmode:21s}: w24b={got_m7:.5f} (exp {exp_m7:.5f}), H1={ref_ev['summary']['h_top1_count']}")
            results_w26c[bname][pmode]["w24b_u2"] = ref_ev["summary"]

            for cname in ("U3_C4_B1_A4", "U3_B2_bio"):
                c_info = luts_w26c[cname]["regime_blind_oof"]
                ev = P2E._eval_sufmax_policy_oof(pmode, obs, bd, c_info["in_luts"], c_info["out_luts"], m7_weights, presets, n_boot=n_boot)
                vs24 = W20C_E._paired_vs_w19a(ev["_arrays"], ref_ev["_arrays"], obs, bd, m7_weights, n_boot=n_boot)
                res_c = PU._make_bac_result_dict(ev["_arrays"]["cmrr"], obs, profile=f"{cname}_{pmode}")
                res_r = PU._make_bac_result_dict(ref_ev["_arrays"]["cmrr"], obs, profile=f"w24b_{pmode}")
                m6_vs = BAC.compute_expected_board_mrr(res_c, res_r, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
                ci_np3a = P2D.cluster_boot_ci(ev["_arrays"]["np3a"] - ref_ev["_arrays"]["np3a"], bd["cl_np3a"], n_boot=n_boot)
                ci_np3b = P2D.cluster_boot_ci(ev["_arrays"]["np3b"] - ref_ev["_arrays"]["np3b"], bd["cl_np3b"], n_boot=n_boot)
                vs_clean = {
                    **{k.replace("_vs_w19a", "_vs_w24b_w26c"): v for k, v in vs24.items()},
                    "m6_sub1_delta_vs_w24b_w26c": round(float(m6_vs["delta"]), 5),
                    "m6_sub1_ci95_vs_w24b_w26c": [round(float(m6_vs["ci_lo"]), 5), round(float(m6_vs["ci_hi"]), 5)],
                    "np3a_pooled_ci_vs_w24b_w26c": ci_np3a,
                    "np3b_pooled_ci_vs_w24b_w26c": ci_np3b,
                }
                entry = dict(ev["summary"])
                entry["vs_w24b_w26c"] = vs_clean
                entry["keep_gates"] = _check_keep_gates_entry(entry, "vs_w24b_w26c")
                results_w26c[bname][pmode][cname] = entry
                log(
                    f"    {pmode:21s} | {cname:11s}        | m7={entry['canon_m7']:.5f} ({vs_clean['canon_delta_vs_w24b_w26c']:+.5f} {vs_clean['canon_ci95_vs_w24b_w26c']}) "
                    f"H1={entry['h_top1_count']:2d} | Ev={vs_clean['enveda_delta_vs_w24b_w26c']:+.5f} TB={vs_clean['timsbench_delta_vs_w24b_w26c']:+.5f} "
                    f"NP3A={ci_np3a['delta']:+.5f} NP3B={ci_np3b['delta']:+.5f}"
                )

    report = {
        "schema_version": "w30a_phase2_w27a_coupled_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run_synthetic": bool(args.dry_run_synthetic),
        "n_boot": int(n_boot),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": final_slice_ov,
        "n_tier2_parents": 0,
        "prior_shrinkage_pct": 0.0,
        "all_weights_nonnegative": True,
        "cache_manifest_sha256": P2B.sha256_file(args.cache_manifest),
        "baseline_parity_28_of_28_passed": True,
        "w27a_parity_checks_16": parity_w27a,
        "w26c_parity_checks_12": parity_w26c,
        "w24b_c1_refit_max_diff_vs_shipped": round(max_w27a_diff, 6),
        "c1_refit_mean_weights": {
            "w24b_u2": {c: round(float(v), 5) for c, v in zip(W27C.W27A_C1_FEAT_COLS, fit_w24["mean_weights"].tolist())},
            "U3_C4_B1_A4": {c: round(float(v), 5) for c, v in zip(W27C.W27A_C1_FEAT_COLS, fit_c4["mean_weights"].tolist())},
            "U3_B2_bio": {c: round(float(v), 5) for c, v in zip(W27C.W27A_C1_FEAT_COLS, fit_b2["mean_weights"].tolist())},
        },
        "c1_refit_picked_l2": {
            "w24b_u2": fit_w24["picked_l2"],
            "U3_C4_B1_A4": fit_c4["picked_l2"],
            "U3_B2_bio": fit_b2["picked_l2"],
        },
        "standalone_c1_oof": standalone_c1,
        "coupled_w27a": results_w27a,
        "keep_gates_w27a": keep_gates_w27a,
        "coupled_legacy_w26c": results_w26c,
        "total_seconds": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {out_p} (28/28 baseline parity assertions PASSED!) in {report['total_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
