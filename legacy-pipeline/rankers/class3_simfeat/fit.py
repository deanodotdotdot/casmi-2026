"""The two arms: rankers/class3/fit.py's procedure with a feature list, on the GLACIER-clean tier-2 molecules.

  arm 0   predict.class3.channel.FEATURES (the channel's 34)
  arm 1   the same plus features.COLUMNS (the GLACIER columns), in that order

Everything else is fit.py's, identical between the arms: XGBoost PARAMS (binary:logistic, eta 0.05, depth 4,
min_child_weight 5, subsample and colsample 0.8, lambda 1, seed 0, 4 threads) and 300 rounds; 5 molecule folds (fit.py's
folds_of: seed 0) over the clean molecules with candidates, the same folds for both arms; the edit prior a target encoding
smoothed with 20 pseudo-candidates, each fold's test rows from its training rows' table and the training rows from an
inner 5-fold split (seed fold + 1); the final model on every clean molecule (inner seed 99) with the prior of all of
them. Out-of-fold P of the training table, then each tier-1 table's P under each arm's final model.

  build/simfeat/models/arm{0,1}.json       the booster (xgboost's JSON) and arm{0,1}_prior.json (the edit prior)
  build/simfeat/p_<table>.parquet         per row: p_arm0, p_arm1 (and p_registered for the tier-1 tables:
                                          predict/class3/channel_c3.json through ChannelModel.proba, as the radius tool)
  results/rankers/class3_simfeat/fit.json the training-tier record: out-of-fold AUC and within-candidate readings per arm,
                                          the gain shares, the GLACIER columns' share in arm 1

  MASS_SPEC_INPUT_ROOT=... .venv/bin/python -I rankers/class3_simfeat/fit.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_simfeat import BUILD, RESULTS, ROOT  # noqa: E402

REGISTERED = ROOT / "predict" / "class3" / "channel_c3.json"
TIER1_TABLES = {"t1radius": BUILD / "t1radius" / "cands.parquet", "t1_class1": BUILD / "cands_t1_class1.parquet"}


def arm_features(arm: int) -> tuple:
    from predict.class3.channel import FEATURES
    from rankers.class3_simfeat.features import COLUMNS
    return tuple(FEATURES) + (tuple(COLUMNS) if arm == 1 else ())


def with_gl(df: pd.DataFrame, gl: pd.DataFrame) -> pd.DataFrame:
    """The table with its GLACIER columns (gl_<table>.parquet: the same rows in the same order)."""
    from rankers.class3_simfeat.features import COLUMNS
    if len(gl) != len(df) or not (gl["smiles"].to_numpy() == df["smiles"].to_numpy()).all() or not (gl["molecule_id"].to_numpy() == df["molecule_id"].to_numpy()).all():
        raise SystemExit("the GLACIER columns are not row-aligned with the table")
    return df.assign(**{c: gl[c].to_numpy() for c in COLUMNS})


def with_prior(df: pd.DataFrame, features: tuple, prior: dict, default: float) -> np.ndarray:
    from rankers.class3.common import prior_column
    X = df[list(features)].to_numpy(np.float64).copy()
    X[:, features.index("edit_prior")] = prior_column(df, prior, default)
    return X


def nested_prior_matrix(train: pd.DataFrame, features: tuple, seed: int) -> np.ndarray:
    """rankers/class3/fit.py's nested_prior_matrix over `features`."""
    from rankers.class3.common import FOLDS, folds_of, prior_column, prior_table
    X = train[list(features)].to_numpy(np.float64).copy()
    j = features.index("edit_prior")
    inner = folds_of(train["molecule_id"], FOLDS, seed)
    f = train["molecule_id"].map(inner).to_numpy()
    for k in range(FOLDS):
        pr, d = prior_table(train[f != k])
        X[f == k, j] = prior_column(train[f == k], pr, d)
    return X


def train(df: pd.DataFrame, features: tuple, rounds: int, seed: int):
    """rankers/class3/fit.py's train over `features`."""
    import xgboost as xgb
    from rankers.class3.fit import PARAMS
    X = nested_prior_matrix(df, features, seed + 1)
    d = xgb.DMatrix(X, label=df["is_answer"].astype(float).to_numpy(), feature_names=list(features), missing=np.nan)
    return xgb.train(PARAMS, d, rounds)


def predict(booster, X: np.ndarray, features: tuple) -> np.ndarray:
    import xgboost as xgb
    return booster.predict(xgb.DMatrix(X, feature_names=list(features), missing=np.nan))


def oof_and_final(c3: pd.DataFrame, features: tuple, rounds: int):
    """(out-of-fold P of the training table, the final booster, its prior table and default): fit.py's main loop."""
    from rankers.class3.common import FOLDS, folds_of, prior_table
    fold = folds_of(c3["molecule_id"])
    f3 = c3["molecule_id"].map(fold).to_numpy()
    p3 = np.full(len(c3), np.nan)
    for k in range(FOLDS):
        tr = c3[f3 != k]
        b = train(tr, features, rounds, k)
        pr, d = prior_table(tr)
        p3[f3 == k] = predict(b, with_prior(c3[f3 == k], features, pr, d), features)
    b = train(c3, features, rounds, 99)
    pr, d = prior_table(c3)
    return p3, b, pr, d, fold


def registered_p(df: pd.DataFrame) -> np.ndarray:
    """The registered model's P (benchmark/class3_radius/read1.py's probabilities)."""
    from predict.class3.channel import FEATURES, ChannelModel
    from rankers.class3.common import candidates_of
    return ChannelModel.read(REGISTERED).proba(df[list(FEATURES)].to_numpy(np.float64), candidates_of(df))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rounds", type=int, default=300)
    args = ap.parse_args()
    from sklearn.metrics import roc_auc_score
    from rankers.class3.fit import PARAMS, within_readings
    from rankers.class3_simfeat.features import COLUMNS
    from rankers.common import git_commit, log
    t0 = time.time()
    (BUILD / "models").mkdir(parents=True, exist_ok=True)
    c3 = with_gl(pd.read_parquet(BUILD / "cands_t2_class3.parquet"), pd.read_parquet(BUILD / "gl_t2_class3.parquet"))
    rec = {"git_commit": git_commit(), "params": PARAMS, "rounds": args.rounds, "training": "tier 2, GLACIER-clean molecules, class-3 mask (build/simfeat/cands_t2_class3.parquet)",
           "rows": len(c3), "molecules": int(c3["molecule_id"].nunique()), "answers": int(c3["is_answer"].sum()),
           "molecules_with_answer": int(c3.loc[c3["is_answer"], "molecule_id"].nunique()), "arms": {}}
    finals = {}
    oof = c3[["molecule_id", "smiles", "is_answer"]].copy()
    for arm in (0, 1):
        feats = arm_features(arm)
        p3, b, pr, d, fold = oof_and_final(c3, feats, args.rounds)
        oof[f"p_arm{arm}"] = p3
        b.save_model(str(BUILD / "models" / f"arm{arm}.json"))
        (BUILD / "models" / f"arm{arm}_prior.json").write_text(json.dumps({"edit_prior": pr, "edit_prior_default": d, "features": list(feats)}) + "\n")
        finals[arm] = (b, pr, d, feats)
        imp = b.get_score(importance_type="total_gain")
        tot = sum(imp.values()) or 1.0
        share = {k: round(v / tot, 4) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])}
        rec["arms"][str(arm)] = {"features": len(feats), "oof_auc": round(float(roc_auc_score(c3["is_answer"], p3)), 4), "oof_within": within_readings(c3, p3),
                                 "gain_share": share, "gl_gain_share": round(sum(v for k, v in share.items() if k in COLUMNS), 4)}
        rec["folds"] = {"k": 5, "seed": 0, "molecules": len(fold)}
        log(f"arm {arm}: {json.dumps({k: rec['arms'][str(arm)][k] for k in ('oof_auc', 'oof_within', 'gl_gain_share')})}")
    oof.to_parquet(BUILD / "oof_t2.parquet", index=False)
    # the tier-1 tables' P under both arms' final models and the registered model
    for name, path in TIER1_TABLES.items():
        glp = BUILD / f"gl_{name}.parquet"
        if not path.exists() or not glp.exists():
            log(f"{name}: no table or no GLACIER columns; skipped")
            continue
        df = with_gl(pd.read_parquet(path), pd.read_parquet(glp))
        out = df[[c for c in ("job", "molecule_id", "smiles") if c in df.columns]].copy()
        for arm, (b, pr, d, feats) in finals.items():
            out[f"p_arm{arm}"] = predict(b, with_prior(df, feats, pr, d), feats)
        out["p_registered"] = registered_p(df)
        out.to_parquet(BUILD / f"p_{name}.parquet", index=False)
        log(f"{name}: P of {len(df):,} rows")
    rec["seconds"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "fit.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote {RESULTS / 'fit.json'}")


if __name__ == "__main__":
    main()
