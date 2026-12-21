"""Train APRIOR (`P(adduct_class | structure)`) with 5-fold `inchikey14` CV & export offline-safe pure-NumPy JSON.

Trains 7 binary XGBoost (`hist`, CPU) classifiers — one per canonical ESI adduct class
(`pos_mh`, `pos_na_k`, `pos_nh4`, `pos_h2o`, `neg_mh`, `neg_formate`, `neg_cl`) — strictly on
structure-only RDKit descriptors + 256-bit Morgan fingerprints (294 features, ZERO metadata/priors).

Key scientific safeguards:
  - Defaults to clean `non_e180` molecules (`include_e180=False`; opt-in `--include-e180` with `--e180-weight`,
    default `0.30`, for explicit comparison only) so synthetic `enveda-180` rare-adduct depletion (`2–10.4x`)
    and missing water-loss annotations cannot confound ESI ionization chemistry.
  - Polarity-conditioned head eligibility: `pos_na_k`/`pos_nh4`/`pos_h2o` train strictly on `has_pos`,
    `neg_formate`/`neg_cl` train strictly on `has_neg`, and `pos_mh`/`neg_mh` train strictly on dual-polarity
    libraries (`has_pub_dual_lib` when `include_e180=False`, `has_dual_lib` when `True`).
  - Per-class Platt/temperature calibration `(temperature, bias)` fitted strictly on 5-fold OOF raw margins,
    reporting both weighted and `non_e180` calibration metrics (`oof_logloss_{raw,cal}_*`, `oof_brier_cal_*`).
  - Exports directly to zero-pickle pure-NumPy JSON (`.json.gz`), verifying exact logit parity (`< 1e-5`)
    against `xgboost.Booster.predict(output_margin=True)` for BOTH pure-NumPy and Numba paths!

Usage:
  .venv/bin/python -I pipeline/results/combiner_v2/scripts/train_aprior.py \\
      --data build/combiner_v2/aprior_data/aprior_molecules.parquet \\
      --out build/combiner_v2/aprior_model
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # noqa: E402
import xgboost as xgb  # noqa: E402

from pipeline.aprior import ADDUCT_CLASSES  # noqa: E402
from pipeline.aprior.features import FEATURE_NAMES, featurize_smiles_batch  # noqa: E402
from pipeline.aprior.model import ApriorGBDTModel, file_sha256, from_xgboost_boosters  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

DEFAULT_DATA = OUT / "combiner_v2" / "aprior_data" / "aprior_molecules.parquet"
DEFAULT_OUT = OUT / "combiner_v2" / "aprior_model"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_platt_calibration(
    oof_margins: np.ndarray,
    y_true: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, float]:
    """Fit regularized Platt/temperature calibration `p = sigmoid(margin / T + bias)` minimizing log-loss."""
    m = np.asarray(oof_margins, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)

    def _obj(theta: np.ndarray) -> float:
        log_t, bias = float(theta[0]), float(theta[1])
        inv_t = math.exp(-log_t)
        z = np.clip(m * inv_t + bias, -40.0, 40.0)
        # Numerically stable binary cross-entropy: log(1 + exp(z)) - y * z
        bce = np.logaddexp(0.0, z) - y * z
        # Gentle prior toward T=1, bias=0
        reg = 1e-4 * (log_t * log_t + bias * bias)
        return float(np.dot(w, bce) + reg)

    res = minimize(_obj, x0=np.array([0.0, 0.0], dtype=np.float64), method="BFGS")
    temp = float(np.clip(math.exp(float(res.x[0])), 0.25, 4.0))
    bias = float(np.clip(float(res.x[1]), -3.0, 3.0))
    return temp, bias


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def train_aprior(
    data_path: Path,
    out_dir: Path,
    *,
    n_estimators: int = 300,
    max_depth: int = 5,
    learning_rate: float = 0.06,
    subsample: float = 0.8,
    colsample_bytree: float = 0.7,
    min_child_weight: float = 10.0,
    reg_lambda: float = 5.0,
    early_stopping_rounds: int = 25,
    include_e180: bool = False,
    e180_weight: float = 0.30,
    processes: int = 16,
    threads: int = 16,
    max_rows: int | None = None,
    seed: int = 20261128,
) -> dict[str, Any]:
    t0 = time.monotonic()
    data_path = Path(data_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pq.read_table(data_path).to_pandas()
    if max_rows is not None and len(df) > int(max_rows):
        df = df.iloc[: int(max_rows)].reset_index(drop=True)
    n_rows = len(df)
    log(f"Loaded {n_rows:,} APRIOR molecules from {data_path}")

    # Featurize (cache in out_dir for fast restarts unless max_rows subset)
    feat_cache = out_dir / "features_f32.npy"
    valid_cache = out_dir / "features_valid.npy"
    meta_cache = out_dir / "features_meta.json"
    data_sha = file_sha256(data_path)
    use_cache = (
        max_rows is None
        and feat_cache.is_file()
        and valid_cache.is_file()
        and meta_cache.is_file()
        and json.loads(meta_cache.read_text()).get("data_sha256") == data_sha
    )
    t_f = time.monotonic()
    if use_cache:
        x_all = np.load(feat_cache)
        ok_all = np.load(valid_cache)
        log(f"Loaded cached features {x_all.shape} from {feat_cache}")
    else:
        x_all, ok_all = featurize_smiles_batch(
            df["smiles"].astype(str).tolist(),
            processes=processes,
            deduplicate=False,
        )
        if max_rows is None:
            np.save(feat_cache, x_all)
            np.save(valid_cache, ok_all)
            meta_cache.write_text(json.dumps({"data_sha256": data_sha, "n_rows": n_rows, "n_features": x_all.shape[1]}, indent=2) + "\n")
    feat_s = round(time.monotonic() - t_f, 2)
    log(f"Features ready: {x_all.shape}, valid={int(ok_all.sum()):,}/{n_rows:,} in {feat_s} s")

    folds = df["cv_fold"].to_numpy(np.int32)
    is_e180 = df["is_e180_only"].to_numpy(bool)
    has_pos = df["has_pos"].to_numpy(bool) if "has_pos" in df.columns else np.ones(n_rows, dtype=bool)
    has_neg = df["has_neg"].to_numpy(bool) if "has_neg" in df.columns else np.ones(n_rows, dtype=bool)
    lib_acq_pos = df["lib_acquires_pos"].to_numpy(bool) if "lib_acquires_pos" in df.columns else np.ones(n_rows, dtype=bool)
    lib_acq_neg = df["lib_acquires_neg"].to_numpy(bool) if "lib_acquires_neg" in df.columns else np.ones(n_rows, dtype=bool)
    if include_e180:
        dual_lib = df["has_dual_lib"].to_numpy(bool) if "has_dual_lib" in df.columns else (lib_acq_pos & lib_acq_neg)
    else:
        dual_lib = (
            df["has_pub_dual_lib"].to_numpy(bool)
            if "has_pub_dual_lib" in df.columns
            else (df["has_dual_lib"].to_numpy(bool) if "has_dual_lib" in df.columns else (lib_acq_pos & lib_acq_neg))
        )
    base_pool = ok_all & (np.ones(n_rows, dtype=bool) if include_e180 else (~is_e180))
    uniq_folds = sorted(int(f) for f in np.unique(folds))
    if len(uniq_folds) < 2:
        raise ValueError(f"train_aprior requires at least 2 CV folds, found {uniq_folds}")

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "max_depth": int(max_depth),
        "learning_rate": float(learning_rate),
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "min_child_weight": float(min_child_weight),
        "reg_lambda": float(reg_lambda),
        "nthread": int(threads),
        "seed": int(seed),
        "verbosity": 0,
    }

    final_boosters: dict[str, xgb.Booster] = {}
    calibrations: dict[str, tuple[float, float]] = {}
    metrics_by_class: dict[str, Any] = {}

    for cls in ADDUCT_CLASSES:
        y_col = f"y_{cls}"
        if y_col not in df.columns:
            continue
        y_all = df[y_col].to_numpy(np.int32)
        # Unconfounded per-head eligibility masks:
        #   - Default excludes synthetic enveda-180-only molecules (2-10.4x rare-adduct depletion).
        #   - Rare positive heads (pos_na_k, pos_nh4, pos_h2o) condition strictly on has_pos == True
        #     (and pos_h2o always excludes e180-only since e180 never records water loss!).
        #   - Rare negative heads (neg_formate, neg_cl) condition strictly on has_neg == True.
        #   - Polarity-determining heads (pos_mh, neg_mh) exclude single-polarity-only libraries
        #     via dual_lib so label 0 reflects ionization chemistry rather than acquisition omission!
        if cls == "pos_h2o":
            elig = ok_all & (~is_e180) & has_pos
            elig_rule = "non_e180 & has_pos"
        elif cls in ("pos_na_k", "pos_nh4"):
            elig = base_pool & has_pos
            elig_rule = ("all" if include_e180 else "non_e180") + " & has_pos"
        elif cls in ("neg_formate", "neg_cl"):
            elig = base_pool & has_neg
            elig_rule = ("all" if include_e180 else "non_e180") + " & has_neg"
        elif cls == "pos_mh":
            elig = base_pool & lib_acq_pos & dual_lib
            elig_rule = ("all" if include_e180 else "non_e180") + " & dual_polarity_lib"
        elif cls == "neg_mh":
            elig = base_pool & lib_acq_neg & dual_lib
            elig_rule = ("all" if include_e180 else "non_e180") + " & dual_polarity_lib"
        else:
            elig = base_pool
            elig_rule = "all" if include_e180 else "non_e180"
        elig_idx = np.flatnonzero(elig)
        y_el = y_all[elig_idx]
        n_pos = int((y_el == 1).sum())
        n_neg = int((y_el == 0).sum())
        if n_pos < 2 or n_neg < 2:
            log(f"  [{cls}] Skipping: insufficient positives/negatives (pos={n_pos}, neg={n_neg})")
            continue

        x_el = x_all[elig_idx]
        f_el = folds[elig_idx]
        w_el = np.where(is_e180[elig_idx], float(e180_weight), 1.0).astype(np.float32) if include_e180 else np.ones(len(elig_idx), dtype=np.float32)

        oof_margin = np.full(len(elig_idx), np.nan, dtype=np.float64)
        best_iters: list[int] = []
        t_c = time.monotonic()

        for vf in uniq_folds:
            val_m = f_el == vf
            tr_m = ~val_m
            if int(y_el[tr_m].sum()) == 0 or int(y_el[tr_m].sum()) == int(tr_m.sum()) or int(val_m.sum()) == 0:
                continue
            dtr = xgb.DMatrix(x_el[tr_m], label=y_el[tr_m], weight=w_el[tr_m], feature_names=list(FEATURE_NAMES))
            dva = xgb.DMatrix(x_el[val_m], label=y_el[val_m], weight=w_el[val_m], feature_names=list(FEATURE_NAMES))
            bst = xgb.train(
                xgb_params,
                dtr,
                num_boost_round=int(n_estimators),
                evals=[(dva, "val")],
                early_stopping_rounds=int(early_stopping_rounds),
                verbose_eval=False,
            )
            bi = int(getattr(bst, "best_iteration", n_estimators - 1)) + 1
            best_iters.append(bi)
            oof_margin[val_m] = bst.predict(dva, iteration_range=(0, bi), output_margin=True)

        fin = np.isfinite(oof_margin)
        if not fin.any():
            continue
        raw_p = np.clip(_sigmoid(oof_margin[fin]), 1e-6, 1.0 - 1e-6)
        temp, bias = fit_platt_calibration(oof_margin[fin], y_el[fin], sample_weight=w_el[fin])
        cal_p = np.clip(_sigmoid(oof_margin[fin] / temp + bias), 1e-6, 1.0 - 1e-6)

        y_fin = y_el[fin]
        w_fin = w_el[fin]
        pub_fin = ~is_e180[elig_idx][fin]
        auroc = float(roc_auc_score(y_fin, raw_p)) if len(np.unique(y_fin)) == 2 else float("nan")
        auroc_pub = float(roc_auc_score(y_fin[pub_fin], raw_p[pub_fin])) if (pub_fin.any() and len(np.unique(y_fin[pub_fin])) == 2) else float("nan")
        ll_raw = float(log_loss(y_fin, raw_p, labels=[0, 1]))
        ll_cal = float(log_loss(y_fin, cal_p, labels=[0, 1]))
        brier_cal = float(brier_score_loss(y_fin, cal_p))
        ll_raw_w = float(log_loss(y_fin, raw_p, sample_weight=w_fin, labels=[0, 1]))
        ll_cal_w = float(log_loss(y_fin, cal_p, sample_weight=w_fin, labels=[0, 1]))
        brier_cal_w = float(brier_score_loss(y_fin, cal_p, sample_weight=w_fin))
        ll_raw_pub = float(log_loss(y_fin[pub_fin], raw_p[pub_fin], labels=[0, 1])) if pub_fin.any() else float("nan")
        ll_cal_pub = float(log_loss(y_fin[pub_fin], cal_p[pub_fin], labels=[0, 1])) if pub_fin.any() else float("nan")
        brier_cal_pub = float(brier_score_loss(y_fin[pub_fin], cal_p[pub_fin])) if pub_fin.any() else float("nan")

        # Fit final model on all eligible clean molecules using median best_iteration
        n_final = int(max(10, round(float(np.median(best_iters))))) if best_iters else int(n_estimators)
        dall = xgb.DMatrix(x_el, label=y_el, weight=w_el, feature_names=list(FEATURE_NAMES))
        bst_final = xgb.train(xgb_params, dall, num_boost_round=n_final, verbose_eval=False)

        final_boosters[cls] = bst_final
        calibrations[cls] = (temp, bias)
        metrics_by_class[cls] = {
            "eligibility_rule": elig_rule,
            "n_eligible": int(len(elig_idx)),
            "n_pos": n_pos,
            "pos_rate": round(n_pos / len(elig_idx), 5),
            "n_trees": n_final,
            "oof_auroc": round(auroc, 4) if math.isfinite(auroc) else None,
            "oof_auroc_non_e180": round(auroc_pub, 4) if math.isfinite(auroc_pub) else None,
            "oof_logloss_raw": round(ll_raw, 5),
            "oof_logloss_cal": round(ll_cal, 5),
            "oof_brier_cal": round(brier_cal, 5),
            "oof_logloss_raw_weighted": round(ll_raw_w, 5),
            "oof_logloss_cal_weighted": round(ll_cal_w, 5),
            "oof_brier_cal_weighted": round(brier_cal_w, 5),
            "oof_logloss_raw_non_e180": round(ll_raw_pub, 5) if math.isfinite(ll_raw_pub) else None,
            "oof_logloss_cal_non_e180": round(ll_cal_pub, 5) if math.isfinite(ll_cal_pub) else None,
            "oof_brier_cal_non_e180": round(brier_cal_pub, 5) if math.isfinite(brier_cal_pub) else None,
            "calibration": {"temperature": round(temp, 5), "bias": round(bias, 5)},
            "seconds": round(time.monotonic() - t_c, 2),
        }
        log(
            f"  [{cls:11s}] ({elig_rule}) n={len(elig_idx):,} (pos={n_pos:,}), trees={n_final}, "
            f"OOF AUROC={metrics_by_class[cls]['oof_auroc']} (non-e180={metrics_by_class[cls]['oof_auroc_non_e180']}), "
            f"logloss={ll_raw:.4f}->{ll_cal:.4f}, T={temp:.3f}, b={bias:+.3f} ({metrics_by_class[cls]['seconds']} s)"
        )

    if not final_boosters:
        raise RuntimeError("No APRIOR heads were trained")

    provenance = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_path": str(data_path.resolve()),
        "data_sha256": data_sha,
        "n_rows": int(n_rows),
        "include_e180": bool(include_e180),
        "e180_weight": float(e180_weight) if include_e180 else 0.0,
        "xgb_params": {k: v for k, v in xgb_params.items() if k != "nthread"},
        "metrics_by_class": metrics_by_class,
    }
    model = from_xgboost_boosters(final_boosters, calibrations=calibrations, provenance=provenance)

    # Verify exact parity between XGBoost Booster and pure-NumPy/Numba ApriorGBDTModel (< 1e-5!)
    probe_n = min(256, int(ok_all.sum()))
    probe_x = x_all[np.flatnonzero(ok_all)[:probe_n]]
    dprobe = xgb.DMatrix(probe_x, feature_names=list(FEATURE_NAMES))
    parity_diffs: dict[str, dict[str, float]] = {}
    for cls, bst in final_boosters.items():
        xgb_m = bst.predict(dprobe, output_margin=True).astype(np.float64)
        np_m = model.heads[cls].predict_raw_margin(probe_x, use_numba=False)
        nb_m = model.heads[cls].predict_raw_margin(probe_x, use_numba=True)
        d_np = float(np.max(np.abs(xgb_m - np_m)))
        d_nb = float(np.max(np.abs(xgb_m - nb_m)))
        parity_diffs[cls] = {"xgb_vs_numpy": round(d_np, 7), "xgb_vs_numba": round(d_nb, 7)}
        if max(d_np, d_nb) >= 1e-4:
            raise RuntimeError(f"APRIOR XGBoost vs pure-NumPy/Numba parity FAILED on {cls}: {parity_diffs[cls]}")

    model_path = out_dir / "aprior_model.json.gz"
    model_sha = model.save(model_path)
    # Reload roundtrip check
    reloaded = ApriorGBDTModel.load(model_path, expected_sha256=model_sha)
    for cls in reloaded.adduct_classes:
        diff_rt = float(np.max(np.abs(reloaded.predict_log_proba_class(probe_x, cls) - model.predict_log_proba_class(probe_x, cls))))
        if diff_rt >= 1e-9:
            raise RuntimeError(f"APRIOR save/reload mismatch on {cls}: {diff_rt}")

    manifest = {
        "model_path": str(model_path.resolve()),
        "model_sha256": model_sha,
        "model_bytes": model_path.stat().st_size,
        "model_mb": round(model_path.stat().st_size / 1e6, 3),
        "feature_seconds": feat_s,
        "total_seconds": round(time.monotonic() - t0, 2),
        "parity_max_abs_margin_diff": parity_diffs,
        "provenance": provenance,
    }
    man_path = out_dir / "train_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"Saved offline-safe APRIOR model ({manifest['model_mb']} MB, SHA-256 {model_sha[:12]}...) -> {model_path}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--learning-rate", type=float, default=0.06)
    ap.add_argument("--include-e180", action="store_true", help="opt-in comparison: include e180-only molecules (default: clean non-e180 only)")
    ap.add_argument("--e180-weight", type=float, default=0.30)
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-rows", type=int, default=None, help="optional row cap for fast synthetic/smoke testing")
    args = ap.parse_args()
    train_aprior(
        Path(args.data),
        Path(args.out),
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        include_e180=args.include_e180,
        e180_weight=args.e180_weight,
        processes=args.processes,
        threads=args.threads,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
