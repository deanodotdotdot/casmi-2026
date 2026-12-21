"""Both arms' channel models on tier 2's class-3 tables, by rankers/class3/fit.py's procedure exactly (its PARAMS with
nthread 4, ROUNDS, the 5 molecule folds with seed 0, the nested edit prior with inner seed k + 1, the final refit with seed
99 on all rows, predict.rerank.export_xgb), the feature list the only parameter:

  arm 0   predict.class3.channel.FEATURES (34) on cands_t2_class3_arm0.parquet; checked against the registered
          predict/class3/channel_c3.json (identical trees, the out-of-fold readings against fit_c3.json)
  arm 1   FEATURES + isdb_only (35) on cands_t2_class3_arm1.parquet

  python -I rankers/class3_isdbref/fit.py        # build/isdbref/models/channel_arm{0,1}.json, oof_arm{0,1}.parquet,
                                                 # results/rankers/class3_isdbref/fit.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_isdbref import BUILD, RESULTS, ROOT  # noqa: E402

REGISTERED = ROOT / "predict" / "class3" / "channel_c3.json"
REGISTERED_FIT = ROOT / "results" / "rankers" / "class3" / "fit_c3.json"
REGISTERED_TABLE = ROOT / "results" / "rankers" / "class3" / "jobs" / "cands_t2_class3.json"


def features(arm: int) -> list[str]:
    from predict.class3.channel import FEATURES
    from rankers.class3_isdbref.tables import FLAG
    return list(FEATURES) + ([FLAG] if arm == 1 else [])


def matrix(df: pd.DataFrame, feats: list[str], prior: dict | None = None, default: float | None = None) -> np.ndarray:
    from rankers.class3.common import prior_column
    X = df[feats].to_numpy(np.float64).copy()
    if prior is not None:
        X[:, feats.index("edit_prior")] = prior_column(df, prior, default)
    return X


def nested_prior_matrix(train: pd.DataFrame, feats: list[str], seed: int) -> np.ndarray:
    """rankers.class3.fit.nested_prior_matrix with a feature list."""
    from rankers.class3.common import FOLDS, folds_of, prior_column, prior_table
    X = train[feats].to_numpy(np.float64).copy()
    inner = folds_of(train["molecule_id"], FOLDS, seed)
    f = train["molecule_id"].map(inner).to_numpy()
    j = feats.index("edit_prior")
    for k in range(FOLDS):
        pr, d = prior_table(train[f != k])
        X[f == k, j] = prior_column(train[f == k], pr, d)
    return X


def train(df: pd.DataFrame, feats: list[str], rounds: int, seed: int):
    import xgboost as xgb
    from rankers.class3.fit import PARAMS
    X = nested_prior_matrix(df, feats, seed + 1)
    d = xgb.DMatrix(X, label=df["is_answer"].astype(float).to_numpy(), feature_names=feats, missing=np.nan)
    return xgb.train(PARAMS, d, rounds)


def predict(booster, X: np.ndarray, feats: list[str]) -> np.ndarray:
    import xgboost as xgb
    return booster.predict(xgb.DMatrix(X, feature_names=feats, missing=np.nan))


def proba(doc: dict, df: pd.DataFrame) -> np.ndarray:
    """P of a table's rows under a channel model JSON (its trees' features; the edit prior from its table)."""
    from predict.rerank import TreeModel
    tm = TreeModel(doc["trees"])
    feats = list(tm.features)
    if not len(df):
        return np.zeros(0)
    return tm.proba(matrix(df, feats, doc["edit_prior"], float(doc["edit_prior_default"])))


def fit_arm(arm: int, rounds: int) -> tuple[dict, dict]:
    from predict.rerank import TreeModel, export_xgb
    from rankers.class3.common import FOLDS, folds_of, prior_table
    from rankers.class3.fit import PARAMS, within_readings
    from rankers.common import git_commit
    from sklearn.metrics import roc_auc_score
    t0 = time.time()
    feats = features(arm)
    c3 = pd.read_parquet(BUILD / f"cands_t2_class3_arm{arm}.parquet")
    fold = folds_of(c3["molecule_id"])
    f3 = c3["molecule_id"].map(fold).to_numpy()
    p3 = np.full(len(c3), np.nan)
    for k in range(FOLDS):
        tr = c3[f3 != k]
        b = train(tr, feats, rounds, k)
        pr, d = prior_table(tr)
        p3[f3 == k] = predict(b, matrix(c3[f3 == k], feats, pr, d), feats)
    b = train(c3, feats, rounds, 99)
    pr, d = prior_table(c3)
    doc = {"format": "class3-channel-1", "trees": export_xgb(b, tuple(feats), {"label": f"isdbref_arm{arm}", "rounds": rounds, "params": PARAMS}),
           "edit_prior": pr, "edit_prior_default": d,
           "meta": {"label": f"isdbref_arm{arm}", "git_commit": git_commit(), "training": f"tier 2, class-3 candidate table (build/isdbref/cands_t2_class3_arm{arm}.parquet)",
                    "rows": len(c3), "molecules": int(c3["molecule_id"].nunique()), "answers": int(c3["is_answer"].sum())}}
    out = BUILD / "models" / f"channel_arm{arm}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc) + "\n")
    Xs = matrix(c3.iloc[:2000], feats, pr, d)
    gap = float(np.abs(TreeModel(doc["trees"]).proba(Xs) - predict(b, Xs, feats)).max())
    c3[["molecule_id", "smiles"]].assign(p=p3).to_parquet(BUILD / f"oof_arm{arm}.parquet", index=False)
    imp = b.get_score(importance_type="total_gain")
    tot = sum(imp.values()) or 1.0
    rec = {"arm": arm, "features": len(feats), "params": PARAMS, "rounds": rounds, "folds": FOLDS, "class3_rows": len(c3),
           "class3_molecules_with_candidates": int(c3["molecule_id"].nunique()), "class3_answers": int(c3["is_answer"].sum()),
           "oof_auc": round(float(roc_auc_score(c3["is_answer"], p3)), 4), "oof_within": within_readings(c3, p3),
           "export": str(out.relative_to(ROOT)), "export_max_abs_difference": gap, "edit_prior_combinations": len(pr), "edit_prior_default": d,
           "gain_share": {k: round(v / tot, 4) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])}, "seconds": round(time.time() - t0, 1)}
    return doc, rec


def main() -> None:
    from rankers.class3.fit import ROUNDS
    from rankers.common import git_commit
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {"git_commit": git_commit()}
    docs = {}
    for arm in (0, 1):
        docs[arm], out[f"arm{arm}"] = fit_arm(arm, ROUNDS)
        print(json.dumps({k: out[f"arm{arm}"][k] for k in ("class3_rows", "class3_answers", "oof_auc", "oof_within")}), flush=True)
    reg = json.loads(REGISTERED.read_text())
    reg_fit = json.loads(REGISTERED_FIT.read_text())
    reg_tab = json.loads(REGISTERED_TABLE.read_text())
    a0 = out["arm0"]
    t0 = pd.read_parquet(BUILD / "cands_t2_class3_arm0.parquet", columns=["molecule_id", "is_answer"])
    out["arm0_vs_registered"] = {
        "table": {"rows": [a0["class3_rows"], reg_tab["rows"]], "molecules_with_candidates": [a0["class3_molecules_with_candidates"], reg_tab["molecules_with_candidates"]],
                  "molecules_with_answer": [int(t0.loc[t0["is_answer"], "molecule_id"].nunique()), reg_tab["molecules_with_answer"]],
                  "answer_rows": [a0["class3_answers"], reg_fit["class3_answers"]]},
        "oof_auc": [a0["oof_auc"], reg_fit["oof_auc"]], "oof_within": [a0["oof_within"], reg_fit["oof_within"]],
        "trees_identical": docs[0]["trees"]["trees"] == reg["trees"]["trees"] if "trees" in reg["trees"] else docs[0]["trees"] == reg["trees"],
        "edit_prior_identical": docs[0]["edit_prior"] == reg["edit_prior"], "edit_prior_default": [docs[0]["edit_prior_default"], reg["edit_prior_default"]]}
    (RESULTS / "fit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["arm0_vs_registered"]), flush=True)


if __name__ == "__main__":
    main()
