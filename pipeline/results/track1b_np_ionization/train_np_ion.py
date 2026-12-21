"""Train and audit APRIOR v2 (Natural-Product Physicochemical Ionization Propensity) models.

Writes:
  - `pipeline/results/track1b_np_ionization/leakage_audit.json`
  - `pipeline/results/track1b_np_ionization/training_metrics.json`
  - `build/track1b_np_ionization/np_ion_logreg.json.gz` + `cache_logreg.npz`
  - `build/track1b_np_ionization/np_ion_gbdt.json.gz` + `cache_gbdt.npz`
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
import xgboost as xgb

from pipeline.aprior.model import _extract_xgb_base_margin_from_raw, _parse_xgb_raw_tree
from pipeline.aprior.np_ionization import (
    FEATURE_NAMES,
    FORMAT_VERSION_GBDT,
    FORMAT_VERSION_LOGREG,
    HEAD_NAMES,
    NpIonizationModel,
    build_training_table,
    featurize_smiles_batch,
    precompute_cube_prob_cache,
)
from pipeline.paths import INPUTS, OUT


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def fit_platt_calibration(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit Platt temperature T > 0 and bias b minimizing NLL on OOF raw logits."""
    z = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)

    def nll(params: np.ndarray) -> float:
        inv_t, b = float(params[0]), float(params[1])
        lin = z * inv_t + b
        # Stable binary cross entropy: log(1 + exp(lin)) - y * lin
        loss = np.mean(np.logaddexp(0.0, lin) - yv * lin)
        # Tiny L2 pull toward (1, 0) to prevent degenerate blowup
        reg = 1e-4 * ((inv_t - 1.0) ** 2 + b ** 2)
        return float(loss + reg)

    res = minimize(nll, x0=np.array([1.0, 0.0]), bounds=[(0.1, 10.0), (-5.0, 5.0)], method="L-BFGS-B")
    inv_t, b = float(res.x[0]), float(res.x[1])
    temp = 1.0 / max(inv_t, 1e-6)
    return round(temp, 6), round(b, 6)


def compute_ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if m.any():
            ece += (float(m.sum()) / float(n)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return round(ece, 5)


def fold_assignment(ik14_list: list[str], n_folds: int = 5) -> np.ndarray:
    return np.array([int(hashlib.blake2b(k.encode("utf-8"), digest_size=4).hexdigest(), 16) % n_folds for k in ik14_list], dtype=np.int64)


def main() -> None:
    t0 = time.monotonic()
    res_dir = ROOT / "pipeline" / "results" / "track1b_np_ionization"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_dir = OUT / "track1b_np_ionization"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Building zero-leakage multi-polarity NP training set...")
    df, audit = build_training_table(ROOT, INPUTS)
    print(f"   {len(df):,} molecules ({int(df['is_cho'].sum()):,} CHO), 0 excluded overlaps.")

    print("2. Featurizing 40 physicochemical acid/base descriptors (processes=6)...")
    t_f = time.monotonic()
    X, ok = featurize_smiles_batch(df["smiles"].tolist(), processes=6, deduplicate=False)
    print(f"   Featurized {int(ok.sum()):,}/{len(df):,} valid SMILES in {time.monotonic() - t_f:.1f}s")

    df = df.loc[ok].reset_index(drop=True)
    X = X[ok].astype(np.float64)
    is_cho = df["is_cho"].to_numpy(dtype=bool)
    folds = fold_assignment(df["ik14"].tolist(), n_folds=5)

    audit["n_valid_featurized_smiles"] = int(len(df))
    audit["n_valid_cho_smiles"] = int(is_cho.sum())
    (res_dir / "leakage_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # 3. Train & 5-fold CV both LogReg and Shallow GBDT
    metrics: dict[str, Any] = {
        "n_train": int(len(df)),
        "n_train_cho": int(is_cho.sum()),
        "n_features": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "logreg": {},
        "gbdt": {},
    }

    logreg_heads: dict[str, Any] = {}
    gbdt_heads: dict[str, Any] = {}

    for head in HEAD_NAMES:
        y = df[head].to_numpy(dtype=np.int64)
        print(f"\n=== Head: {head} (pos rate all={y.mean():.3f}, CHO={y[is_cho].mean():.3f}) ===")

        # --- Model A: L2 Logistic Regression ---
        oof_lr = np.zeros(len(y), dtype=np.float64)
        for f in range(5):
            tr = folds != f
            va = folds == f
            mu = X[tr].mean(axis=0)
            sd = X[tr].std(axis=0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            clf = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs")
            clf.fit((X[tr] - mu) / sd, y[tr])
            oof_lr[va] = clf.decision_function((X[va] - mu) / sd)

        t_lr, b_lr = fit_platt_calibration(oof_lr, y)
        p_lr = _sigmoid(oof_lr / t_lr + b_lr)
        auc_lr_all = float(roc_auc_score(y, p_lr))
        auc_lr_cho = float(roc_auc_score(y[is_cho], p_lr[is_cho]))
        brier_lr = float(brier_score_loss(y, p_lr))
        ece_lr = compute_ece(p_lr, y)
        print(f"  LogReg OOF: AUC_all={auc_lr_all:.4f}, AUC_CHO={auc_lr_cho:.4f}, Brier={brier_lr:.4f}, ECE={ece_lr:.4f}, T={t_lr:.3f}, b={b_lr:.3f}")

        # Fit full LogReg
        mu_full = X.mean(axis=0)
        sd_full = X.std(axis=0)
        sd_full = np.where(sd_full > 1e-12, sd_full, 1.0)
        clf_full = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs")
        clf_full.fit((X - mu_full) / sd_full, y)
        logreg_heads[head] = {
            "mean": [round(float(v), 6) for v in mu_full],
            "scale": [round(float(v), 6) for v in sd_full],
            "coef": [round(float(v), 6) for v in clf_full.coef_[0]],
            "intercept": round(float(clf_full.intercept_[0]), 6),
            "temperature": t_lr,
            "bias": b_lr,
        }
        metrics["logreg"][head] = {
            "oof_auc_all": round(auc_lr_all, 4),
            "oof_auc_cho": round(auc_lr_cho, 4),
            "oof_brier": round(brier_lr, 4),
            "oof_ece": ece_lr,
            "temperature": t_lr,
            "bias": b_lr,
        }

        # --- Model B: Shallow Regularized GBDT ---
        xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 4,
            "eta": 0.06,
            "min_child_weight": 20.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 5.0,
            "reg_alpha": 1.0,
            "nthread": 4,
            "seed": 20261202,
            "tree_method": "hist",
        }
        oof_gb = np.zeros(len(y), dtype=np.float64)
        best_rounds: list[int] = []
        X32 = X.astype(np.float32)
        for f in range(5):
            tr = folds != f
            va = folds == f
            dtr = xgb.DMatrix(X32[tr], label=y[tr])
            dva = xgb.DMatrix(X32[va], label=y[va])
            bst = xgb.train(
                xgb_params,
                dtr,
                num_boost_round=300,
                evals=[(dva, "val")],
                early_stopping_rounds=25,
                verbose_eval=False,
            )
            br = int(bst.best_iteration) + 1
            best_rounds.append(br)
            oof_gb[va] = bst.predict(dva, output_margin=True, iteration_range=(0, br))

        t_gb, b_gb = fit_platt_calibration(oof_gb, y)
        p_gb = _sigmoid(oof_gb / t_gb + b_gb)
        auc_gb_all = float(roc_auc_score(y, p_gb))
        auc_gb_cho = float(roc_auc_score(y[is_cho], p_gb[is_cho]))
        brier_gb = float(brier_score_loss(y, p_gb))
        ece_gb = compute_ece(p_gb, y)
        n_rounds = int(round(float(np.median(best_rounds))))
        print(f"  GBDT   OOF: AUC_all={auc_gb_all:.4f}, AUC_CHO={auc_gb_cho:.4f}, Brier={brier_gb:.4f}, ECE={ece_gb:.4f}, T={t_gb:.3f}, b={b_gb:.3f}, rounds={n_rounds}")

        # Fit full GBDT
        dall = xgb.DMatrix(X32, label=y)
        bst_full = xgb.train(xgb_params, dall, num_boost_round=n_rounds, verbose_eval=False)
        raw_model = json.loads(bytes(bst_full.save_raw(raw_format="json")))
        trees = [_parse_xgb_raw_tree(tr) for tr in raw_model["learner"]["gradient_booster"]["model"]["trees"]]
        gbdt_heads[head] = {
            "base_margin": _extract_xgb_base_margin_from_raw(raw_model),
            "temperature": t_gb,
            "bias": b_gb,
            "n_trees": len(trees),
            "trees": trees,
        }
        metrics["gbdt"][head] = {
            "oof_auc_all": round(auc_gb_all, 4),
            "oof_auc_cho": round(auc_gb_cho, 4),
            "oof_brier": round(brier_gb, 4),
            "oof_ece": ece_gb,
            "temperature": t_gb,
            "bias": b_gb,
            "n_trees": len(trees),
        }

    # Save both pure-NumPy JSON models
    prov = {
        "n_train": int(len(df)),
        "n_train_cho": int(is_cho.sum()),
        "training_libraries": audit["training_libraries"],
        "overlap_with_excluded_keys": 0,
    }
    lr_model = NpIonizationModel({
        "format_version": FORMAT_VERSION_LOGREG,
        "feature_names": list(FEATURE_NAMES),
        "heads": logreg_heads,
        "provenance": prov,
    })
    lr_path = out_dir / "np_ion_logreg.json.gz"
    lr_sha = lr_model.save(lr_path)

    gb_model = NpIonizationModel({
        "format_version": FORMAT_VERSION_GBDT,
        "feature_names": list(FEATURE_NAMES),
        "heads": gbdt_heads,
        "provenance": prov,
    })
    gb_path = out_dir / "np_ion_gbdt.json.gz"
    gb_sha = gb_model.save(gb_path)

    print(f"\nSaved LogReg ({lr_path.stat().st_size:,} B, sha={lr_sha[:12]}) and GBDT ({gb_path.stat().st_size:,} B, sha={gb_sha[:12]})")

    # 4. Precompute dev04_cube probability caches for fast sweep & hook
    print("\n3. Precomputing dev04_cube probability caches...")
    cube_dir = INPUTS / "dev04_cube"
    c_lr = precompute_cube_prob_cache(lr_path, cube_dir, out_dir / "cache_logreg.npz", processes=6)
    c_gb = precompute_cube_prob_cache(gb_path, cube_dir, out_dir / "cache_gbdt.npz", processes=6)
    print(f"   Caches written: {c_lr.name}, {c_gb.name}")

    # 5. Read-only diagnostic AUC on dev04_cube answers (Enveda NPs & Public NPs, CHO & all)
    import pyarrow.parquet as pq
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    bc = pq.read_table(cube_dir / "base_candidates.parquet", columns=["molecule_id", "smiles", "is_answer"]).to_pandas()
    ans = bc[bc["is_answer"].astype(bool)].drop_duplicates("molecule_id")
    m = mols_df.merge(ans[["molecule_id", "smiles"]], on="molecule_id", how="inner")
    m_x, m_ok = featurize_smiles_batch(m["smiles"].tolist(), processes=4, deduplicate=False)
    m = m.loc[m_ok].reset_index(drop=True)
    m_x = m_x[m_ok]
    is_cho_col = m_x[:, FEATURE_NAMES.index("is_cho")] > 0.5

    diag_aucs: dict[str, Any] = {}
    for model_name, model in [("logreg", lr_model), ("gbdt", gb_model)]:
        probs = model.predict_proba_all(m_x, p_clip=1e-6)
        diag_aucs[model_name] = {}
        for ds_name in ("enveda_natural_products", "public_natural_products"):
            ds_mask = (m["dataset"] == ds_name).to_numpy()
            res_ds: dict[str, Any] = {}
            for sub_label, smask in [("all", ds_mask), ("cho", ds_mask & is_cho_col)]:
                sub_m = m.loc[smask]
                y_neg = sub_m["has_neg"].astype(int).to_numpy()
                y_pos = sub_m["has_pos"].astype(int).to_numpy()
                y_neg_mh = sub_m["adducts_csv"].fillna("").astype(str).str.contains(r"\[M-H\]-|\[M-H2O-H\]-").astype(int).to_numpy()
                y_neg_form = sub_m["adducts_csv"].fillna("").astype(str).str.contains(r"\[M\+CH2O2-H\]-").astype(int).to_numpy()
                y_pos_h2o = sub_m["adducts_csv"].fillna("").astype(str).str.contains(r"\[M-H2O\+H\]\+|\[M-2H2O\+H\]\+").astype(int).to_numpy()
                entry: dict[str, Any] = {"n": int(smask.sum())}
                for h_name, y_v in [
                    ("has_neg_mode", y_neg),
                    ("has_pos_mode", y_pos),
                    ("neg_mh", y_neg_mh),
                    ("neg_formate", y_neg_form),
                    ("pos_h2o", y_pos_h2o),
                ]:
                    if len(np.unique(y_v)) == 2:
                        entry[h_name] = round(float(roc_auc_score(y_v, probs[h_name][smask])), 4)
                    else:
                        entry[h_name] = None
                res_ds[sub_label] = entry
            diag_aucs[model_name][ds_name] = res_ds
    metrics["dev04_diagnostic_aucs"] = diag_aucs
    metrics["models"] = {
        "logreg": {"path": str(lr_path), "size_bytes": lr_path.stat().st_size, "sha256": lr_sha},
        "gbdt": {"path": str(gb_path), "size_bytes": gb_path.stat().st_size, "sha256": gb_sha},
    }
    metrics["elapsed_s"] = round(time.monotonic() - t0, 1)

    (res_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("\n=== Diagnostic AUCs on dev04_cube answers (read-only) ===")
    print(json.dumps(diag_aucs, indent=2))
    print(f"\nDone in {metrics['elapsed_s']}s.")


if __name__ == "__main__":
    main()
