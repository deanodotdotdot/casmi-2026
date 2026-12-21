"""The channel's model on the training tier (results/rankers/class3/README.md, "The training-tier fit"): XGBoost trees
(binary:logistic) over predict.class3.channel.FEATURES on tier 2's class-3 candidate table (build/rankers/class3/
cands_t2_class3.parquet: the molecule and its aliases hidden from the pool, its spectra hidden from the library), out of
fold by molecule (5 folds, seed 0) for every reading on tier 2, then refit on all of it and exported.

The edit prior (the edit_prior feature) is a target encoding of each candidate's edit combinations: a fold's test rows
take the table of its training rows (rankers.class3.common.prior_table), and the training rows take the tables of an
inner 5-fold split of the training rows, so no row's prior saw its own label. The export holds the table of all of
tier 2's rows.

  .venv/bin/python -I rankers/class3/fit.py --label c3 [--rounds 300]
writes build/rankers/class3/models/channel_<label>.json (the export: predict.class3.channel.ChannelModel's format),
build/rankers/class3/oof_<label>.parquet (molecule_id, smiles, mask, p: out-of-fold P of tier 2's class-3 and class-1
tables), results/rankers/class3/fit_<label>.json (the training-tier readings).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3.common import BUILD, COL, FEATURES, FOLDS, RESULTS, folds_of, prior_column, prior_table, table  # noqa: E402

PARAMS = {"objective": "binary:logistic", "eta": 0.05, "max_depth": 4, "min_child_weight": 5.0, "subsample": 0.8, "colsample_bytree": 0.8,
          "lambda": 1.0, "seed": 0, "nthread": 4, "eval_metric": "logloss"}
ROUNDS = 300


def with_prior(df: pd.DataFrame, prior: dict, default: float) -> np.ndarray:
    X = df[list(FEATURES)].to_numpy(np.float64).copy()
    X[:, COL["edit_prior"]] = prior_column(df, prior, default)
    return X


def nested_prior_matrix(train: pd.DataFrame, seed: int) -> np.ndarray:
    """The training rows' matrix with each row's edit prior from an inner split that never saw its molecule."""
    X = train[list(FEATURES)].to_numpy(np.float64).copy()
    inner = folds_of(train["molecule_id"], FOLDS, seed)
    f = train["molecule_id"].map(inner).to_numpy()
    for k in range(FOLDS):
        pr, d = prior_table(train[f != k])
        X[f == k, COL["edit_prior"]] = prior_column(train[f == k], pr, d)
    return X


def train(df: pd.DataFrame, rounds: int, seed: int):
    import xgboost as xgb
    X = nested_prior_matrix(df, seed + 1)
    d = xgb.DMatrix(X, label=df["is_answer"].astype(float).to_numpy(), feature_names=list(FEATURES), missing=np.nan)
    return xgb.train(PARAMS, d, rounds)


def predict(booster, X: np.ndarray) -> np.ndarray:
    import xgboost as xgb
    return booster.predict(xgb.DMatrix(X, feature_names=list(FEATURES), missing=np.nan))


def within_readings(df: pd.DataFrame, p: np.ndarray) -> dict:
    """Per molecule with candidates: the answer among them, its rank by p (ties by SMILES), hit@1/3/5 and the MRR within."""
    d = df.assign(p=p).sort_values(["molecule_id", "p", "smiles"], ascending=[True, False, True], kind="stable")
    d["r"] = d.groupby("molecule_id").cumcount() + 1
    first = d[d["is_answer"]].groupby("molecule_id")["r"].min()
    n = d["molecule_id"].nunique()
    return {"molecules_with_candidates": int(n), "with_answer": int(len(first)), "hit1": int((first <= 1).sum()), "hit3": int((first <= 3).sum()),
            "hit5": int((first <= 5).sum()), "mrr_within_with_answer": round(float((1 / first).mean()), 4) if len(first) else None,
            "answer_rank_median": float(first.median()) if len(first) else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    args = ap.parse_args()
    from predict.rerank import TreeModel, export_xgb
    from rankers.common import git_commit, log
    t0 = time.time()
    c3, c1 = table(2, "class3"), table(2, "class1")
    fold = folds_of(c3["molecule_id"])
    f3 = c3["molecule_id"].map(fold).to_numpy()
    f1 = c1["molecule_id"].map(lambda m: fold.get(m, -1)).to_numpy()
    p3, p1 = np.full(len(c3), np.nan), np.full(len(c1), np.nan)
    for k in range(FOLDS):
        tr = c3[f3 != k]
        b = train(tr, args.rounds, k)
        pr, d = prior_table(tr)
        p3[f3 == k] = predict(b, with_prior(c3[f3 == k], pr, d))
        if (f1 == k).any():
            p1[f1 == k] = predict(b, with_prior(c1[f1 == k], pr, d))
        log(f"fold {k}: {len(tr):,} training rows, {int(tr['is_answer'].sum()):,} answers")
    if (f1 < 0).any():  # class-1 rows of molecules without class-3 candidates: the full model's (no label of theirs was seen)
        pass
    b = train(c3, args.rounds, 99)
    pr, d = prior_table(c3)
    doc = {"format": "class3-channel-1", "trees": export_xgb(b, FEATURES, {"label": args.label, "rounds": args.rounds, "params": PARAMS}),
           "edit_prior": pr, "edit_prior_default": d,
           "meta": {"label": args.label, "git_commit": git_commit(), "training": "tier 2, class-3 candidate table (build/rankers/class3/cands_t2_class3.parquet)",
                    "rows": len(c3), "molecules": int(c3["molecule_id"].nunique()), "answers": int(c3["is_answer"].sum())}}
    out = BUILD / "models" / f"channel_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc) + "\n")
    if (f1 < 0).any():
        p1[f1 < 0] = predict(b, with_prior(c1[f1 < 0], pr, d))
    # the export reproduces the booster
    tm = TreeModel(doc["trees"])
    Xs = with_prior(c3.iloc[:2000], pr, d)
    gap = float(np.abs(tm.proba(Xs) - predict(b, Xs)).max())
    oof = pd.concat([c3[["molecule_id", "smiles"]].assign(mask="class3", p=p3), c1[["molecule_id", "smiles"]].assign(mask="class1", p=p1)], ignore_index=True)
    oof.to_parquet(BUILD / f"oof_{args.label}.parquet", index=False)
    from sklearn.metrics import roc_auc_score
    rec = {"label": args.label, "git_commit": git_commit(), "params": PARAMS, "rounds": args.rounds, "folds": FOLDS,
           "class3_rows": len(c3), "class3_answers": int(c3["is_answer"].sum()),
           "oof_auc": round(float(roc_auc_score(c3["is_answer"], p3)), 4) if c3["is_answer"].any() else None,
           "oof_within": within_readings(c3, p3), "export": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out), "export_max_abs_difference": gap,
           "edit_prior_combinations": len(pr), "edit_prior_default": d,
           "edit_prior_top": dict(sorted(pr.items(), key=lambda kv: -kv[1])[:15]), "seconds": round(time.time() - t0, 1)}
    imp = b.get_score(importance_type="total_gain")
    tot = sum(imp.values()) or 1.0
    rec["gain_share"] = {k: round(v / tot, 4) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"fit_{args.label}.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"fit {args.label}: {json.dumps({k: rec[k] for k in ('class3_rows', 'class3_answers', 'oof_auc', 'oof_within', 'export_max_abs_difference')})}")


if __name__ == "__main__":
    main()
