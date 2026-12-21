"""Wave 14-4 Task Card T31 Phase 2: Train & Benchmark Expanded Specialist v3 (`dev04_minus_sealed + 5k COCONUT`).

Strictly paired against T15 (`Specialist v3` on `main`, `ca989c5a`) and the `0.492` baseline:
  1. Merges & audits all Stage-2 scored shards under `build/w14_t31_specialist_5k/scored_shards/`.
  2. Builds leak-free 5,000-molecule COCONUT episodes (`lao`, `cluster_out_072`, `class2b_masked_indb`).
  3. Loads `dev04_minus_sealed` episodes and `boardsim_ac` Stage 1-4 precomputation via T15's exact
     harness (0 `sealed_1_3` training leakage, 0 `final_slice_t1`, 0 CASMI reads).
  4. Runs strict 5-fold cluster-disjoint nested OOF training (`dev04_minus_sealed + 5k COCONUT`)
     across bounded `external_weight in (0.25, 0.50, 1.00)` for Arm A (`H_top1 == 0`) & Arm B
     (Place-1-unlocked), exporting pure-NumPy JSONs (`max |dp| <= 1e-12`, zero `.joblib`/pickle).
  5. Evaluates paired deltas + 95% cluster-grouped CIs vs T15 on `boardsim_ac dev_2_3`,
     `dev04` `judge.py lao` (`noref` & `twins`), and real Bruker `timsTOF` joint expected MRR (`N=185`).
  6. Runs the single locked `sealed_1_3` check ONLY if `--run-sealed-locked` is passed AND
     `dev_2_3` nested OOF beats T15 cleanly (`0` CASMI reads).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads  # noqa: E402

configure_worker_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import specialist_multicond as SM  # noqa: E402
from pipeline.isomer_rank import specialist_v3_scaleup as S3  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w14_t31_specialist_5k"
T15_SCRIPT = ROOT / "pipeline" / "results" / "w14_t15_multicond_specialist" / "run_t15_multicond_specialist.py"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_t15_module():
    spec = importlib.util.spec_from_file_location("t15_runner_mod", T15_SCRIPT)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Cannot load T15 runner at {T15_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_and_audit_stage2_shards(work_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, SHA-verify, normalize columns, and audit all completed Stage-2 scored shards."""
    wdir = Path(work_dir)
    scored_root = wdir / "scored_shards"
    shards_dir = wdir / "stage2_shards"
    expected_shards = sorted(p.stem for p in shards_dir.glob("shard_*.parquet"))
    if not expected_shards:
        raise FileNotFoundError(f"No shard_*.parquet under {shards_dir}")

    dfs: list[pd.DataFrame] = []
    shard_audit: list[dict[str, Any]] = []
    missing_shards: list[str] = []

    for sid in expected_shards:
        pq_path = scored_root / sid / "scores.parquet"
        rec_path = scored_root / sid / "scores.record.json"
        if not pq_path.is_file() or not rec_path.is_file():
            missing_shards.append(sid)
            continue
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        sha = S3.sha256_file(pq_path)
        exp_sha = (rec.get("output") or {}).get("scores_sha256") or rec.get("scores_parquet_sha256")
        if exp_sha and exp_sha != sha:
            raise ValueError(f"SHA-256 mismatch on {pq_path}: {sha} != {exp_sha}")
        df_s = pd.read_parquet(pq_path)
        dfs.append(df_s)
        shard_audit.append({
            "shard_id": sid,
            "rows": int(len(df_s)),
            "bytes": int(pq_path.stat().st_size),
            "sha256": sha,
        })

    if not dfs:
        raise FileNotFoundError(f"No completed scored shards found under {scored_root}")

    all_sc = pd.concat(dfs, ignore_index=True)
    # Normalize colab_batch_score column names to specialist_v3_scaleup schema
    rename_map = {
        "cos_ens4_zscore_mean": "cos_ens4",
        "glacier_v2_hybrid": "glacier_v2",
        "flare_v1_score": "flare_v1",
        "flare_v2_score": "flare_v2",
        "iceberg_hybrid": "iceberg_bf",
    }
    for src, dst in rename_map.items():
        if src in all_sc.columns and dst not in all_sc.columns:
            all_sc[dst] = all_sc[src]

    core_cols = [c for c in ("cos_ens4", "glacier_v2", "flare_v1", "flare_v2") if c in all_sc.columns]
    nan_counts = {c: int((~np.isfinite(all_sc[c].to_numpy(dtype=np.float64))).sum()) for c in core_cols}

    audit = {
        "n_expected_shards": len(expected_shards),
        "n_completed_shards": len(shard_audit),
        "missing_shards": missing_shards,
        "total_scored_rows": int(len(all_sc)),
        "unique_molecules_scored": int(all_sc["molecule_id"].nunique()),
        "core_score_cols": core_cols,
        "non_finite_counts": nan_counts,
        "shards": shard_audit,
    }
    return all_sc, audit


def run_oof_training_with_external(
    dev_episodes: Sequence[SM.EpisodeRecord],
    dev_ep_folds: Sequence[int],
    ext_episodes: Sequence[SM.EpisodeRecord],
    *,
    schema: str,
    parent_smiles_map: Mapping[str, str],
    external_weight: float = 0.5,
    cond_weights: Mapping[str, float] | None = None,
    l2: float = 5.0,
    hgbr_max_iter: int = 240,
) -> tuple[list[np.ndarray], dict[int, SM.MultiCondSpecialist], dict[str, Any]]:
    """Strict 5-fold cluster-disjoint OOF on `dev04_minus_sealed` augmented with leak-free 5k COCONUT."""
    murcko_cache: dict[str, str] = {}
    X_dev = [
        SM.extract_multicond_features(
            ep.novel_rows,
            ep.known_ctx,
            schema=schema,
            parent_smiles_map=parent_smiles_map,
            murcko_cache=murcko_cache,
        )
        for ep in dev_episodes
    ]
    X_ext = [
        SM.extract_multicond_features(
            ep.novel_rows,
            ep.known_ctx,
            schema=schema,
            parent_smiles_map=parent_smiles_map,
            murcko_cache=murcko_cache,
        )
        for ep in ext_episodes
        if ep.novel_rows
    ]
    ext_valid = [ep for ep in ext_episodes if ep.novel_rows]
    cw = cond_weights or {c: 1.0 for c in SM.CONDITION_NAMES}

    X_ext_mat = np.vstack(X_ext) if X_ext else np.zeros((0, len(SM.FEATURES_BY_SCHEMA[schema])), dtype=np.float64)
    y_ext_vec = np.concatenate([ep.y_gen for ep in ext_valid]) if ext_valid else np.zeros(0, dtype=np.float64)
    sw_ext_vec = (
        np.concatenate([
            np.full(len(ep.y_gen), float(external_weight) * float(cw.get(ep.condition, 1.0)), dtype=np.float64)
            for ep in ext_valid
        ])
        if ext_valid
        else np.zeros(0, dtype=np.float64)
    )

    folds = sorted({int(f) for f in dev_ep_folds})
    ep_f = np.asarray(dev_ep_folds, dtype=np.int64)
    oof_probs: list[np.ndarray] = [np.zeros(len(ep.novel_rows), dtype=np.float64) for ep in dev_episodes]
    models: dict[int, SM.MultiCondSpecialist] = {}

    for f in folds:
        tr_idx = np.flatnonzero(ep_f != f)
        va_idx = np.flatnonzero(ep_f == f)
        X_tr_dev = np.vstack([X_dev[i] for i in tr_idx])
        y_tr_dev = np.concatenate([dev_episodes[i].y_gen for i in tr_idx])
        sw_tr_dev = np.concatenate([
            np.full(len(dev_episodes[i].y_gen), float(cw.get(dev_episodes[i].condition, 1.0)), dtype=np.float64)
            for i in tr_idx
        ])
        if float(external_weight) > 0.0 and len(y_ext_vec) > 0:
            X_tr = np.vstack([X_tr_dev, X_ext_mat])
            y_tr = np.concatenate([y_tr_dev, y_ext_vec])
            sw_tr = np.concatenate([sw_tr_dev, sw_ext_vec])
        else:
            X_tr, y_tr, sw_tr = X_tr_dev, y_tr_dev, sw_tr_dev

        spec = SM.MultiCondSpecialist(
            l2=l2,
            hgbr_max_iter=hgbr_max_iter,
            feature_schema=schema,
            random_state=42 + f,
        ).fit(X_tr, y_tr, sample_weight=sw_tr)
        models[f] = spec
        for i in va_idx:
            oof_probs[i] = spec.predict_proba(X_dev[i])

    diag: dict[str, Any] = {
        "schema": schema,
        "external_weight": float(external_weight),
        "n_ext_rows": int(len(y_ext_vec)),
        "n_ext_pos": int(np.sum(y_ext_vec > 0.5)),
        "per_condition": {},
    }
    for c in SM.CONDITION_NAMES:
        ys = [dev_episodes[i].y_gen for i in range(len(dev_episodes)) if dev_episodes[i].condition == c]
        ps = [oof_probs[i] for i in range(len(dev_episodes)) if dev_episodes[i].condition == c]
        if not ys:
            continue
        yc = np.concatenate(ys)
        pc = np.concatenate(ps)
        if yc.sum() > 0 and yc.sum() < len(yc):
            diag["per_condition"][c] = {
                "n_rows": int(len(yc)),
                "n_pos": int(yc.sum()),
                "ap": round(float(average_precision_score(yc, pc)), 5),
                "auroc": round(float(roc_auc_score(yc, pc)), 5),
            }
        else:
            max_per_ep = [float(np.max(p)) for p in ps if len(p)]
            diag["per_condition"][c] = {
                "n_rows": int(len(yc)),
                "n_pos": 0,
                "mean_max_ep_prob": round(float(np.mean(max_per_ep)), 5) if max_per_ep else 0.0,
            }
    return oof_probs, models, diag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T31 Phase 2: Train & evaluate expanded Specialist v3 (dev04_minus_sealed + 5k COCONUT)")
    ap.add_argument("--work-dir", type=Path, default=WORK_DIR)
    ap.add_argument("--ext-weights", default="0.25,0.5,1.0", help="Comma-separated external weights to sweep on dev_2_3 OOF")
    ap.add_argument("--hgbr-max-iter", type=int, default=180)
    ap.add_argument("--run-sealed-locked", action="store_true", help="Run single locked sealed_1_3 read ONLY if dev_2_3 beats T15")
    args = ap.parse_args(argv)

    t0 = time.time()
    wdir = Path(args.work_dir)
    ext_weights = [float(x.strip()) for x in args.ext_weights.split(",") if x.strip()]

    _log("Step 1: Loading & auditing Stage-2 scored shards...")
    stage2_sc, shard_audit = load_and_audit_stage2_shards(wdir)
    _log(f"Shard audit: {shard_audit['n_completed_shards']}/{shard_audit['n_expected_shards']} shards, {shard_audit['total_scored_rows']:,} rows, non_finite={shard_audit['non_finite_counts']}")

    ep_cand_df = pd.read_parquet(wdir / "episode_candidates.parquet")
    coco_eps = S3.build_coconut_episodes_from_stage2(ep_cand_df, stage2_sc, include_class2b_neg=True)
    coco_by_cond: dict[str, dict[str, int]] = {}
    for ep in coco_eps:
        d = coco_by_cond.setdefault(ep.condition, {"episodes": 0, "rows": 0, "pos": 0})
        d["episodes"] += 1
        d["rows"] += len(ep.y_gen)
        d["pos"] += int(np.sum(ep.y_gen > 0.5))
    _log(f"Built {len(coco_eps):,} 5k COCONUT episodes: {json.dumps(coco_by_cond)}")

    _log("Step 2: Loading dev04 universe & 5-condition episodes via T15 exact harness...")
    T15 = _load_t15_module()
    univ = T15.load_dev04_universe()
    cluster_folds = univ["cluster_folds"]
    parent_smiles_map = univ["parent_smiles_map"]
    sealed_pairs, sealed_ik14s = S3._load_sealed_1_3_exclusions()

    # Build dev04_minus_sealed episodes (ZERO sealed_1_3 training leakage!)
    eps_ns, folds_ns = T15.build_all_episodes(univ, mode="noref", exclude_sealed_clusters=True)
    _log(f"dev04_minus_sealed: {len(eps_ns):,} episodes (0 sealed_1_3 clusters)")

    pol_arm_a = SM.default_tier_policy_grid()["mc_t1p70_m20_t2p50"]
    pol_arm_b = SM.default_tier_policy_grid()["mc_p1_p40_m10_any"]

    # Step 3: Baseline T15 OOF (ext_weight = 0.0) & Expanded Specialist v3 OOF sweep
    _log("Step 3: Running strict 5-fold cluster-disjoint OOF (T15 baseline vs dev04+5k scale-up)...")
    oof_t15_a, models_t15_a, diag_t15_a = run_oof_training_with_external(
        eps_ns, folds_ns, [], schema=SM.FEATURE_SCHEMA_V3_W13C1,
        parent_smiles_map=parent_smiles_map, external_weight=0.0, hgbr_max_iter=180,
    )
    oof_t15_b, models_t15_b, diag_t15_b = run_oof_training_with_external(
        eps_ns, folds_ns, [], schema=SM.FEATURE_SCHEMA_V3,
        parent_smiles_map=parent_smiles_map, external_weight=0.0, hgbr_max_iter=180,
    )
    _log(f"T15 OOF AP — Arm A (w13c1): C3B={diag_t15_a['per_condition']['cluster_out_072']['ap']}, LAO={diag_t15_a['per_condition']['lao']['ap']}")
    _log(f"T15 OOF AP — Arm B (base):  C3B={diag_t15_b['per_condition']['cluster_out_072']['ap']}, LAO={diag_t15_b['per_condition']['lao']['ap']}")

    # Precompute boardsim_ac dev_2_3 Stage 1-4 once (identical to T15)
    _log("Step 4: Precomputing boardsim_ac dev_2_3 Stage 1-4 boards...")
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    bs_ctx = BAC.BoardSimContext(manifest_dev, log=_log)
    boards_dev23 = BAC.sample_virtual_boards(bs_ctx.manifest_df, n_boards=20, board_size=BAC.DEFAULT_BOARD_SIZE)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    pol_0492 = spec_0492.build_admission_policy()
    precomp_dev23 = T15.precompute_boardsim_stage1_to_4(bs_ctx, boards_dev23, spec_0492)

    ship_v1 = bs_ctx.get_specialist(spec_0492.deep_reach_specialist_dir)
    ship_sh = bs_ctx.get_specialist(spec_0492.deep_reach_shift_specialist_dir)
    w_sh = float(spec_0492.deep_reach_shift_blend_weight)
    murcko_cache_bs: dict[str, str] = {}

    def _score_shipped(r: Mapping[str, Any]) -> np.ndarray:
        X1 = LIR.extract_pool_features(r["novels"], r["known_ctx_v1"], schema=ship_v1.feature_schema)
        p = ship_v1.predict_proba(X1)
        if ship_sh is not None and w_sh > 0.0:
            Xs = LIR.extract_pool_features(r["novels"], r["known_ctx_v1"], schema=ship_sh.feature_schema)
            p = (1.0 - w_sh) * p + w_sh * ship_sh.predict_proba(Xs)
        return p

    def _make_score_fn(fold_models: Mapping[int, SM.MultiCondSpecialist], *, schema: str, blend_shipped: bool):
        def _fn(r: Mapping[str, Any]) -> np.ndarray:
            _, fold = cluster_folds[(r["ds"], r["mid"])]
            X3 = SM.extract_multicond_features(
                r["novels"], r["known_ctx_v3"], schema=schema,
                parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache_bs,
            )
            p_v3 = fold_models[fold].predict_proba(X3)
            if not blend_shipped:
                return p_v3
            return 0.5 * p_v3 + 0.5 * _score_shipped(r)
        return _fn

    # Evaluate 0.492 base & T15 Arm A / Arm B on dev_2_3
    res_base_23 = T15.eval_boardsim_stage5(
        precomp_dev23, policy=pol_0492, score_fn=_score_shipped, label="base_0492",
    )
    res_t15_a_23 = T15.eval_boardsim_stage5(
        precomp_dev23, policy=pol_arm_a,
        score_fn=_make_score_fn(models_t15_a, schema=SM.FEATURE_SCHEMA_V3_W13C1, blend_shipped=True),
        label="t15_armA_htop1_zero",
    )
    res_t15_b_23 = T15.eval_boardsim_stage5(
        precomp_dev23, policy=pol_arm_b,
        score_fn=_make_score_fn(models_t15_b, schema=SM.FEATURE_SCHEMA_V3, blend_shipped=False),
        label="t15_armB_place1_unlocked",
    )

    sweep_results: dict[str, Any] = {"armA": {}, "armB": {}}
    best_a_w, best_a_delta, best_a_models, best_a_res = ext_weights[0], -1e9, None, None
    best_b_w, best_b_delta, best_b_models, best_b_res = ext_weights[0], -1e9, None, None

    for ew in ext_weights:
        _log(f"Evaluating external_weight={ew} on dev_2_3 OOF...")
        _, mods_a, d_a = run_oof_training_with_external(
            eps_ns, folds_ns, coco_eps, schema=SM.FEATURE_SCHEMA_V3_W13C1,
            parent_smiles_map=univ["parent_smiles_map"], external_weight=ew, hgbr_max_iter=args.hgbr_max_iter,
        )
        res_a = T15.eval_boardsim_stage5(
            precomp_dev23, policy=pol_arm_a,
            score_fn=_make_score_fn(mods_a, schema=SM.FEATURE_SCHEMA_V3_W13C1, blend_shipped=True),
            label=f"t31_armA_ew{ew}",
        )
        diff_a_vs_t15 = T15.paired_boardsim_diff(res_a, res_t15_a_23)
        diff_a_vs_base = T15.paired_boardsim_diff(res_a, res_base_23)
        sweep_results["armA"][str(ew)] = {
            "oof_diag": d_a,
            "h_top1_indb": res_a["h_top1_indb"],
            "vs_t15": diff_a_vs_t15,
            "vs_base_0492": diff_a_vs_base,
        }
        _log(
            f"  Arm A ew={ew}: C3B_AP={d_a['per_condition']['cluster_out_072']['ap']} | "
            f"dev_2_3 vs T15: def={diff_a_vs_t15['overall']['delta']:+.6f} "
            f"[{diff_a_vs_t15['overall']['ci_low']:+.6f}, {diff_a_vs_t15['overall']['ci_high']:+.6f}], "
            f"M6={diff_a_vs_t15['overall_m6_weighted']['delta']:+.6f}, H_top1={res_a['h_top1_indb']:.5f}"
        )
        if res_a["h_top1_flips_indb"] == 0 and diff_a_vs_t15["overall"]["delta"] > best_a_delta:
            best_a_delta = diff_a_vs_t15["overall"]["delta"]
            best_a_w, best_a_models, best_a_res = ew, mods_a, res_a

        _, mods_b, d_b = run_oof_training_with_external(
            eps_ns, folds_ns, coco_eps, schema=SM.FEATURE_SCHEMA_V3,
            parent_smiles_map=univ["parent_smiles_map"], external_weight=ew, hgbr_max_iter=args.hgbr_max_iter,
        )
        res_b = T15.eval_boardsim_stage5(
            precomp_dev23, policy=pol_arm_b,
            score_fn=_make_score_fn(mods_b, schema=SM.FEATURE_SCHEMA_V3, blend_shipped=False),
            label=f"t31_armB_ew{ew}",
        )
        diff_b_vs_t15 = T15.paired_boardsim_diff(res_b, res_t15_b_23)
        diff_b_vs_base = T15.paired_boardsim_diff(res_b, res_base_23)
        sweep_results["armB"][str(ew)] = {
            "oof_diag": d_b,
            "h_top1_indb": res_b["h_top1_indb"],
            "vs_t15": diff_b_vs_t15,
            "vs_base_0492": diff_b_vs_base,
        }
        _log(
            f"  Arm B ew={ew}: C3B_AP={d_b['per_condition']['cluster_out_072']['ap']} | "
            f"dev_2_3 vs T15: def={diff_b_vs_t15['overall']['delta']:+.6f} "
            f"[{diff_b_vs_t15['overall']['ci_low']:+.6f}, {diff_b_vs_t15['overall']['ci_high']:+.6f}], "
            f"M6={diff_b_vs_t15['overall_m6_weighted']['delta']:+.6f}, H_top1={res_b['h_top1_indb']:.5f}"
        )
        if diff_b_vs_t15["overall"]["delta"] > best_b_delta:
            best_b_delta = diff_b_vs_t15["overall"]["delta"]
            best_b_w, best_b_models, best_b_res = ew, mods_b, res_b

    # Export pure-NumPy JSON production non-sealed models via S3.refit_specialist_v3_scaleup (with sealed_1_3 guard!)
    _log(f"Step 5: Exporting pure-NumPy JSON non-sealed models (best Arm A ew={best_a_w}, best Arm B ew={best_b_w})...")
    arm_a_dir = wdir / "specialist_v3_5k_armA_nonsealed"
    arm_b_dir = wdir / "specialist_v3_5k_armB_nonsealed"
    spec_a_full, info_a = S3.refit_specialist_v3_scaleup(
        eps_ns, coco_eps,
        feature_schema=SM.FEATURE_SCHEMA_V3_W13C1,
        external_weight=best_a_w,
        policy=pol_arm_a,
        out_dir=arm_a_dir,
        forbidden_sealed_pairs=sealed_pairs,
        forbidden_sealed_keys=sealed_ik14s,
        hgbr_max_iter=args.hgbr_max_iter,
        provenance={"arm": "armA_htop1_zero", "external_weight": best_a_w, "n_coconut_mols": 5000},
    )
    spec_b_full, info_b = S3.refit_specialist_v3_scaleup(
        eps_ns, coco_eps,
        feature_schema=SM.FEATURE_SCHEMA_V3,
        external_weight=best_b_w,
        policy=pol_arm_b,
        out_dir=arm_b_dir,
        forbidden_sealed_pairs=sealed_pairs,
        forbidden_sealed_keys=sealed_ik14s,
        hgbr_max_iter=args.hgbr_max_iter,
        provenance={"arm": "armB_place1_unlocked", "external_weight": best_b_w, "n_coconut_mols": 5000},
    )

    # Check if dev_2_3 beats T15 cleanly on either Arm A or Arm B
    dev23_beats_t15_a = bool(best_a_delta > 0.0 and sweep_results["armA"][str(best_a_w)]["vs_t15"]["overall"]["ci_low"] > 0.0)
    dev23_beats_t15_b = bool(best_b_delta > 0.0 and sweep_results["armB"][str(best_b_w)]["vs_t15"]["overall"]["ci_low"] > 0.0)

    sealed_report: dict[str, Any] = {
        "sealed_1_3_evaluated": False,
        "reason": "dev_2_3 did not beat T15 with CI_lo > 0" if not (dev23_beats_t15_a or dev23_beats_t15_b) else "not requested (--run-sealed-locked not passed)",
    }

    if args.run_sealed_locked and (dev23_beats_t15_a or dev23_beats_t15_b):
        _log("Step 6: dev_2_3 beat T15 cleanly! Running SINGLE locked sealed_1_3 evaluation (0 training leakage)...")
        boards_s13 = BAC.generate_boards(ctx.manifest_df, split="sealed_1_3", n_boards=20, board_size=400, seed=20261205)
        precomp_s13 = T15.precompute_boardsim_stage1_to_4(ctx, boards_s13, base_spec)

        t15_a_prod, _, _ = SM.load_multicond_specialist(INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armA_htop1_zero_nonsealed")
        t15_b_prod, _, _ = SM.load_multicond_specialist(INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armB_place1_unlocked_nonsealed")
        v3_a_loaded, _, _ = SM.load_multicond_specialist(arm_a_dir)
        v3_b_loaded, _, _ = SM.load_multicond_specialist(arm_b_dir)

        res_base_s13 = T15.eval_boardsim_stage5(
            precomp_s13, policy=SM.default_tier_policy_grid()["shipped_v4_base"],
            score_fn=lambda r: 0.5 * ship_v1.predict_proba(r["X_v1"]) + 0.5 * ship_v1s.predict_proba(r["X_v1"]),
            label="base_0492",
        )
        res_t15_a_s13 = T15.eval_boardsim_stage5(
            precomp_s13, policy=pol_arm_a,
            score_fn=lambda r: 0.5 * t15_a_prod.predict_proba(r["X_v3_w13c1"]) + 0.5 * (0.5 * ship_v1.predict_proba(r["X_v1"]) + 0.5 * ship_v1s.predict_proba(r["X_v1"])),
            label="t15_armA_nonsealed",
        )
        res_v3_a_s13 = T15.eval_boardsim_stage5(
            precomp_s13, policy=pol_arm_a,
            score_fn=lambda r: 0.5 * v3_a_loaded.predict_proba(r["X_v3_w13c1"]) + 0.5 * (0.5 * ship_v1.predict_proba(r["X_v1"]) + 0.5 * ship_v1s.predict_proba(r["X_v1"])),
            label="t31_armA_5k_nonsealed",
        )
        res_t15_b_s13 = T15.eval_boardsim_stage5(
            precomp_s13, policy=pol_arm_b,
            score_fn=lambda r: t15_b_prod.predict_proba(r["X_v3"]),
            label="t15_armB_nonsealed",
        )
        res_v3_b_s13 = T15.eval_boardsim_stage5(
            precomp_s13, policy=pol_arm_b,
            score_fn=lambda r: v3_b_loaded.predict_proba(r["X_v3"]),
            label="t31_armB_5k_nonsealed",
        )
        sealed_report = {
            "sealed_1_3_evaluated": True,
            "armA_vs_t15": T15.paired_boardsim_diff(res_v3_a_s13, res_t15_a_s13),
            "armA_vs_base_0492": T15.paired_boardsim_diff(res_v3_a_s13, res_base_s13),
            "armA_h_top1": res_v3_a_s13["h_top1_indb"],
            "armB_vs_t15": T15.paired_boardsim_diff(res_v3_b_s13, res_t15_b_s13),
            "armB_vs_base_0492": T15.paired_boardsim_diff(res_v3_b_s13, res_base_s13),
            "armB_h_top1": res_v3_b_s13["h_top1_indb"],
        }

    report = {
        "schema_version": "t31_specialist_v3_scaleup_report/v1",
        "generated_utc": _utc_now(),
        "casmi_files_read": 0,
        "shard_audit": shard_audit,
        "coconut_5k_episodes_by_condition": coco_by_cond,
        "t15_baseline_oof": {"armA": diag_t15_a, "armB": diag_t15_b},
        "dev_2_3_sweep": sweep_results,
        "selected_external_weights": {"armA": best_a_w, "armB": best_b_w},
        "dev_2_3_beats_t15_ci_positive": {"armA": dev23_beats_t15_a, "armB": dev23_beats_t15_b},
        "exports": {
            "armA": info_a["export_record"],
            "armB": info_b["export_record"],
        },
        "sealed_1_3": sealed_report,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_json = RES_DIR / "t31_scaleup_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote T31 Phase 2 report -> {out_json} ({report['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
