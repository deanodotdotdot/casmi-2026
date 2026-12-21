"""The two-stage re-ranker (results/rankers/twostage/README.md): leak-free trees trained on all of tier 2 with the
regrouped lists (stage 1), then GLACIER's evidence inside same-formula groups by a pairwise model fitted on the
GLACIER-clean tier-2 molecules (stage 2, predict/adjust.py).

  .venv/bin/python -I rankers/twostage.py stage1 --label leakfree                # the trees (regrouped lists trained on), exported
  .venv/bin/python -I rankers/twostage.py stage1 --label leakfree_plain --plain  # the plain twin (regrouped lists read only)
  .venv/bin/python -I rankers/twostage.py fit                                     # stage 2 on the clean tier-2 molecules' out-of-fold margins
  .venv/bin/python -I rankers/twostage.py read                                    # tier 1 on the GLACIER-clean dev set, and the rule
  .venv/bin/python -I rankers/twostage.py register [--iteration 2]                # the variant merge_rerank_leakfree_glacier (a candidate only)
second iteration (results/rankers/twostage/README.md, "Second iteration"):
  .venv/bin/python -I rankers/twostage.py stage1 --label leakfree2 --plain-validation   # rounds chosen on the plain queries only
  .venv/bin/python -I rankers/twostage.py stage1 --label leakfree400 --max-rounds 400   # the control, R4's twin
  .venv/bin/python -I rankers/twostage.py fit2                                    # one term (max cosine), margin standardised per list, class-1 lists too
  .venv/bin/python -I rankers/twostage.py read2                                   # the second rule; results/rankers/twostage/read2.json
  .venv/bin/python -I rankers/twostage.py parity --iteration 2
  .venv/bin/python -I rankers/twostage.py columns                                 # label-free facts about the GLACIER columns
  .venv/bin/python -I rankers/twostage.py parity                                  # serving against the table mirror, label-free
  .venv/bin/python -I rankers/twostage.py diagnose --models frag2_analogue_regroup frag2_analogue_plain_dev   # information only

stage1: S5's procedure (rankers/stack.py: rank:ndcg, 2:1, variant A, max_depth 4, min_child_weight 10) on FEATURES plus
the frag2 and analogue columns, every tier-2 molecule of build/rankers/regroup/dev_all.txt, the resample regrouped lists
appended at weight share 0.20 (rankers.regroup.Augmented; --plain: read out of fold only), the rounds chosen over at
most MAX_ROUNDS (benchmark.merge_rerank.MAX_ITER, set here: rankers/stack.py has no cap option on main); 5-fold
GroupKFold over the plain rows' molecules (rankers.regroup.folds), each fold's test rows on frag2's per-fold loss tables
(rankers/folds.py); refit on every trained row and exported to predict/rerank_model_<label>.json (the JSON predictor
checked against XGBoost's predict on tier 2's rows). Writes the out-of-fold margin of every tier-2 row (plain and
regrouped) to build/rankers/twostage/oof_margins_<label>.parquet and results/rankers/twostage/stage1_<label>.json.

fit: the pairs (answer, non-answer rival) of each list's answer group among the GLACIER-scored candidates of the 699
clean tier-2 molecules (their plain class-2 lists and their resample regrouped lists), with stage 1's out-of-fold
margins; an intercept-free L2 logistic regression on the pairs' differences of (margin, glacier_cos, glacier_cos_max,
glacier_cos * [glacier_n >= 2]), both orientations, each list's pairs sharing the list's weight (1 plain, 0.25
regrouped); the columns scaled by their weighted RMS; C chosen by 5-fold GroupKFold over molecules at the lowest
held-out weighted log-loss; gamma = the terms' coefficients over the margin's. Also the tier-2 out-of-fold reading of the
two-stage order on the clean molecules, stage 2 cross-fitted over stage 1's folds (C re-chosen inside each), the
uncentred convention for information, and the behaviour on groups of two. results/rankers/twostage/adjust_fit.json.

read: tier 1, the molecules of build/rankers/regroup/dev_glacier_clean.txt (GLACIER-clean, the final slice excluded),
the realistic readings (rankers/realistic.py) of merge_rerank_combined3 (shipped), the two-stage order, stage 1 and its
plain twin, the paired differences and the expected board delta, the rule of the README, and the regrouped resample
table when it exists. results/rankers/twostage/read.json and .md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchmark.merge_rerank as MR  # noqa: E402
import rankers.realistic as RL  # noqa: E402
from predict.adjust import Adjustment, KIND  # noqa: E402
from predict.rerank import FEATURES, TreeModel, export_xgb  # noqa: E402
from rankers import folds as FO  # noqa: E402
from rankers import regroup  # noqa: E402
from rankers.common import BUILD, MERGE_BUILD, RESULTS, ROOT, dump, git_commit, log, read_ids, score_path, write_atomic  # noqa: E402
from rankers.stack import CLASS2, OBJECTIVE, S5_SETTING, VARIANT, StackTier, restrict  # noqa: E402

TW_BUILD = BUILD / "twostage"
TW_RESULTS = RESULTS / "twostage"
SCORERS = ("frag2", "analogue")
GLACIER = "glacier"
MAX_ROUNDS = 800
THREADS = 12  # the per-job cap of this phase (raised from 4 by the user on 2 November 2026)
WEIGHT_SHARE = 0.20
REGROUPED_LIST_WEIGHT = regroup.retier_weight(WEIGHT_SHARE, CLASS2) / CLASS2  # 0.25: a regrouped list's weight against a plain class-2 list's
CLEAN = BUILD / "glacier" / "clean_ids.txt"
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
ADJ_COLUMNS = {"cos": "glacier_cos", "cos_max": "glacier_cos_max", "n": "glacier_n"}
N_MIN = 2
PAIR_COLUMNS = ("d_margin", "d_cos", "d_cos_max", "d_cos_multi")
METHOD = "merge_rerank_leakfree_glacier"
STAGE1 = "leakfree"
PLAIN = "leakfree_plain"
PARAMS = ROOT / "predict" / "merge_params.json"
FIT = TW_RESULTS / "adjust_fit.json"
MIX = "mostly new (20/40/40)"


def tier2_clean() -> set[str]:
    """The GLACIER-clean tier-2 molecules (build/rankers/glacier/clean_ids.txt holds both tiers; tier 2's ids are b2_*)."""
    return {m for m in read_ids(CLEAN) if m.startswith("b2_")}


# ---------------------------------------------------------------------------------------------------------- stage 1

def fit_selected(X, y, w, mol, qid, valid_ok, setting: dict, features) -> tuple:
    """benchmark.merge_rerank.fit with the inner validation metric over the rows `valid_ok` of the validation molecules
    only (the second iteration: the plain queries); the same GroupShuffleSplit over molecules, the same training rows
    (the validation molecules' other rows are in neither), the refit on every row with the round chosen."""
    import xgboost as xgb
    from sklearn.model_selection import GroupShuffleSplit
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=MR.INNER_VALIDATION, random_state=0).split(X, y, mol))
    va = va[valid_ok[va]]
    metric, best = MR.METRIC[OBJECTIVE]
    params = {"objective": OBJECTIVE, "eval_metric": metric, **MR.XGB_FIXED, **setting}
    dtr, _ = MR.dmatrix(X[tr], y[tr], w[tr], qid[tr], OBJECTIVE, features)
    dva, _ = MR.dmatrix(X[va], y[va], w[va], qid[va], OBJECTIVE, features)
    hist: dict = {}
    xgb.train(params, dtr, MR.MAX_ITER, evals=[(dva, "val")], evals_result=hist, verbose_eval=False)
    curve = np.asarray(hist["val"][metric])
    n_best = int(np.argmin(curve) if best is min else np.argmax(curve)) + 1
    dall, _ = MR.dmatrix(X, y, w, qid, OBJECTIVE, features)
    booster = xgb.train(params, dall, n_best)
    return MR.Fitted(booster, features), n_best, round(float(curve[n_best - 1]), 6)


def plain_rows(aug) -> np.ndarray:
    return np.r_[np.ones(aug.plain.n, bool), np.zeros(aug.retier.n, bool)]


def cross_validate_selected(aug, features, test_matrix) -> tuple[np.ndarray, list]:
    """rankers.regroup.cross_validate with fit_selected (the plain queries in each fold's inner validation)."""
    X, y, w = aug.matrix(features), aug.y.astype(int), aug.weights(CLASS2)
    ok = plain_rows(aug)
    score = np.full(aug.n, np.nan)
    iters = []
    for tr, te in regroup.folds(aug):
        m, n_best, _ = fit_selected(X[tr], y[tr], w[tr], aug.mol[tr], aug.group[tr], ok[tr], S5_SETTING, features)
        score[te] = m.raw(test_matrix[te])
        iters.append(n_best)
    return score, iters


def stage1(label: str, plain: bool, threads: int, max_rounds: int = MAX_ROUNDS, plain_validation: bool = False) -> dict:
    """The trees (the module docstring). `plain_validation`: the second iteration's round selection, on the plain queries
    only; `max_rounds`: the cap (800; 400 for the control)."""
    if plain and plain_validation:
        raise SystemExit("the plain twin's validation holds plain queries only already")
    MR.MAX_ITER = max_rounds
    MR.XGB_FIXED["nthread"] = threads
    t0 = time.time()
    keep = read_ids(regroup.DEV_ALL)
    t2 = StackTier(2, False, list(SCORERS), fold_losses=True)
    t2r = StackTier(2, True, list(SCORERS), variant="resample", fold_losses=True)
    if not set(t2.ids) <= keep:
        raise SystemExit("dev_all.txt does not hold every tier-2 molecule")
    t2, t2r = restrict(t2, keep), restrict(t2r, keep)
    folds_same = FO.draw_folds(t2) == [FO.folds()[k] for k in sorted(FO.folds())]
    if not folds_same:
        raise SystemExit("the stage-1 folds are not the per-fold loss tables' folds")
    aug = regroup.Augmented(t2, t2r, None if plain else WEIGHT_SHARE)
    feats = tuple(FEATURES) + tuple(t2.extra_names)
    log(f"stage 1 {label}: tier 2 {len(t2.ids):,} molecules, {t2.n:,} rows; regrouped {len(t2r.ids):,} molecules, {t2r.n:,} rows "
        f"({'read only' if plain else f'trained on, query weight {regroup.retier_weight(WEIGHT_SHARE, CLASS2):.4g}'}); {len(feats)} features; "
        f"at most {MR.MAX_ITER} rounds, {threads} threads")
    if plain_validation:
        oof, iters = cross_validate_selected(aug, feats, aug.matrix_oof(feats))
    else:
        oof, iters = regroup.cross_validate(aug, feats, S5_SETTING, CLASS2, OBJECTIVE, aug.matrix_oof(feats))
    oof_p, oof_r = aug.split(oof)
    log(f"  out of fold: fold rounds {iters} ({time.time() - t0:.0f} s)")
    if plain_validation:
        tr = aug.trained
        model, n_best, metric = fit_selected(aug.matrix(feats)[tr], aug.y[tr].astype(int), aug.weights(CLASS2)[tr], aug.mol[tr], aug.group[tr],
                                             plain_rows(aug)[tr], S5_SETTING, feats)
    else:
        model, n_best, metric = regroup.fit_rows(aug, feats, S5_SETTING, CLASS2, OBJECTIVE)
    log(f"  refit: {n_best} rounds, inner metric {metric} ({time.time() - t0:.0f} s)")
    # the export, checked on tier 2's rows (no tier-1 row is scored before the read)
    import xgboost as xgb
    booster = model.model
    meta = {"scorers": list(SCORERS), "setting": S5_SETTING, "rounds": n_best, "max_rounds": max_rounds, "objective": OBJECTIVE, "weighting": "2:1",
            "round_selection": "plain queries only" if plain_validation else "every trained query of the validation molecules",
            "variant": VARIANT, "keep_ids": str(regroup.DEV_ALL.relative_to(ROOT)), "git_commit": git_commit(),
            "trained_on": "tier 2 (rankers/twostage.py stage1)", "retier_train": None if plain else "resample",
            "retier_weight_share": None if plain else WEIGHT_SHARE, "stage": "two-stage stage 1 (results/rankers/twostage/README.md)"}
    exp = export_xgb(booster, feats, meta)
    mpath = ROOT / "predict" / f"rerank_model_{label}.json"
    mpath.write_text(json.dumps(exp) + "\n")
    booster.save_model(str(ROOT / "predict" / f"rerank_model_{label}.xgb.json"))
    X2 = t2.matrix(feats)
    diff = float(np.max(np.abs(TreeModel(exp).raw(X2).astype(np.float64) - booster.predict(xgb.DMatrix(X2, feature_names=list(feats)), output_margin=True))))
    if diff > 1e-5:
        raise SystemExit(f"the JSON export disagrees with XGBoost's predict by {diff}")
    # the out-of-fold margins of every tier-2 row
    parts = []
    for name, t, m in (("plain", t2, oof_p), ("retier", t2r, oof_r)):
        parts.append(pd.DataFrame({"table": name, "condition": t.cond, "molecule_id": t.ids[t.mol], "candidate_key": t.keys, "position": t.position,
                                   "is_answer": t.y, "margin": m}))
    write_atomic(pd.concat(parts, ignore_index=True), TW_BUILD / f"oof_margins_{label}.parquet")
    # tier-2 out-of-fold readings: every molecule and the 699 clean ones
    rr = MR.rr_by_condition(t2, MR.order_key(t2, oof_p, VARIANT))
    rr_r = MR.rr_by_condition(t2r, MR.order_key(t2r, oof_r, VARIANT))["class2"]
    clean = tier2_clean()
    c2, c2r = np.isin(t2.ids, list(clean)), np.isin(t2r.ids, list(clean))
    doc = {"label": label, "plain_twin": plain, "git_commit": git_commit(), "scorers": list(SCORERS), "features": len(feats),
           "procedure": {"objective": OBJECTIVE, "setting": S5_SETTING, "weighting": "2:1", "variant": VARIANT, "fixed": MR.XGB_FIXED, "max_rounds": max_rounds,
                         "round_selection": "plain queries only" if plain_validation else "every trained query of the validation molecules",
                         "regrouped": {"table": "build/merge/rerank_t2_retier_resample.parquet", "trained": not plain,
                                       "weight_share": None if plain else WEIGHT_SHARE,
                                       "query_weight": 0.0 if plain else regroup.retier_weight(WEIGHT_SHARE, CLASS2)},
                         "frag2_fold_losses": {"used": True, "folds_are_the_loss_tables_folds": folds_same}},
           "molecules": {"tier2": len(t2.ids), "regrouped": len(t2r.ids), "tier2_clean": int(c2.sum()), "regrouped_clean": int(c2r.sum())},
           "rows": {"tier2": int(t2.n), "regrouped": int(t2r.n)},
           "rounds": {"refit": n_best, "folds": iters, "inner_metric": metric, "cap_reached": bool(n_best >= max_rounds or max(iters) >= max_rounds)},
           "export": {"path": str(mpath.relative_to(ROOT)), "max_abs_difference_margin_tier2": diff},
           "oof_margins": str((TW_BUILD / f"oof_margins_{label}.parquet").relative_to(ROOT)),
           "tier2_out_of_fold": {"all": MR.reading(rr, t2.ids), "clean": MR.reading(rr, t2.ids, keep=c2)},
           "tier2_out_of_fold_regrouped_class2": {"all": {"n": len(t2r.ids), "mrr": MR.r4(rr_r.mean()), "ci95": MR.interval(rr_r)},
                                                  "clean": {"n": int(c2r.sum()), "mrr": MR.r4(rr_r[c2r].mean()), "ci95": MR.interval(rr_r[c2r])}},
           "seconds": round(time.time() - t0, 1)}
    dump(doc, TW_RESULTS / f"stage1_{label}.json")
    log(f"stage 1 {label}: tier-2 out of fold 20/40/40 {doc['tier2_out_of_fold']['all']['mixes']['20/40/40']['mrr']}, regrouped class2 "
        f"{doc['tier2_out_of_fold_regrouped_class2']['all']['mrr']}; {doc['seconds']} s")
    return doc


# ---------------------------------------------------------------------------------------------------------- stage 2

def tier2_rows(label: str, molecules: set[str]) -> pd.DataFrame:
    """Every row of the clean molecules' tier-2 lists (plain, all five conditions; regrouped, class 2) with stage 1's
    out-of-fold margin, the GLACIER columns and the composition; `list` names (table, condition, molecule)."""
    m = pd.read_parquet(TW_BUILD / f"oof_margins_{label}.parquet")
    m = m[m["molecule_id"].isin(molecules)]
    out = []
    for table, name, variant in (("plain", "rerank_t2.parquet", None), ("retier", "rerank_t2_retier_resample.parquet", "resample")):
        comp = pd.read_parquet(MERGE_BUILD / name, columns=["condition", "molecule_id", "candidate_key", "composition"])
        g = pd.read_parquet(score_path(GLACIER, 2, table == "retier", None, variant), columns=["condition", "molecule_id", "candidate_key", *ADJ_COLUMNS.values()])
        for d in (comp, g):
            d["molecule_id"] = d["molecule_id"].astype(str)
        x = m[m["table"] == table].merge(comp, on=["condition", "molecule_id", "candidate_key"], how="left", validate="1:1")
        x = x.merge(g, on=["condition", "molecule_id", "candidate_key"], how="left", validate="1:1")
        out.append(x)
    d = pd.concat(out, ignore_index=True)
    d["list"] = d["table"] + "|" + d["condition"] + "|" + d["molecule_id"]
    return d


def pairs_of(d: pd.DataFrame) -> pd.DataFrame:
    """The pairs of the class-2 lists of `d` (tier2_rows): each (answer, non-answer rival) of an answer's group among the
    scored candidates, the four differences, the pair's weight and its molecule."""
    s = d[(d["condition"] == "class2") & d[ADJ_COLUMNS["cos"]].notna()].copy()
    s["g_cos"], s["g_cos_max"] = s[ADJ_COLUMNS["cos"]], s[ADJ_COLUMNS["cos_max"]]
    s["g_cos_multi"] = np.where(s[ADJ_COLUMNS["n"]].fillna(0) >= N_MIN, s[ADJ_COLUMNS["cos"]], 0.0)
    keys = ["list", "table", "molecule_id", "composition"]
    cols = ["margin", "g_cos", "g_cos_max", "g_cos_multi", "candidate_key"]
    a, r = s[s["is_answer"]][keys + cols], s[~s["is_answer"]][keys + cols]
    p = a.merge(r, on=keys, suffixes=("_a", "_r"))
    if p.empty:
        return p
    na = p.groupby("list")["candidate_key_a"].transform("nunique")
    nr = p.groupby("list")["candidate_key_r"].transform("nunique")
    p["weight"] = np.where(p["table"] == "retier", REGROUPED_LIST_WEIGHT, 1.0) / (na * nr)
    p["d_margin"] = p["margin_a"] - p["margin_r"]
    for t in ("cos", "cos_max", "cos_multi"):
        p[f"d_{t}"] = p[f"g_{t}_a"] - p[f"g_{t}_r"]
    return p


def logistic(D: np.ndarray, w: np.ndarray, C: float):
    """The intercept-free L2 logistic regression on the pairs' differences D (label 1) and -D (label 0)."""
    from sklearn.linear_model import LogisticRegression
    X = np.vstack([D, -D])
    y = np.r_[np.ones(len(D)), np.zeros(len(D))]
    m = LogisticRegression(C=C, fit_intercept=False, max_iter=5000, tol=1e-10)
    m.fit(X, y, sample_weight=np.r_[w, w])
    return m.coef_[0].astype(np.float64)


def pair_logloss(D: np.ndarray, w: np.ndarray, beta: np.ndarray) -> float:
    z = D @ beta
    return float(np.sum(w * np.logaddexp(0.0, -z)) / np.sum(w))


def fit_pairs(p: pd.DataFrame, n_splits: int = 5) -> dict:
    """The scale, C chosen by GroupKFold over molecules, the refit and gamma (the module docstring)."""
    from sklearn.model_selection import GroupKFold
    D = p[list(PAIR_COLUMNS)].to_numpy(np.float64)
    w = p["weight"].to_numpy(np.float64)
    scale = np.sqrt((w[:, None] * D ** 2).sum(axis=0) / w.sum())
    if not (scale > 0).all():
        raise ValueError(f"a pair column without spread: {dict(zip(PAIR_COLUMNS, scale))}")
    Ds = D / scale
    groups = p["molecule_id"].to_numpy()
    cv = []
    splits = list(GroupKFold(n_splits=n_splits).split(Ds, groups=groups))
    for C in C_GRID:
        losses = [pair_logloss(Ds[te], w[te], logistic(Ds[tr], w[tr], C)) for tr, te in splits]
        cv.append({"C": C, "heldout_logloss": round(float(np.mean(losses)), 6), "by_fold": [round(x, 6) for x in losses]})
    best = min(cv, key=lambda r: (r["heldout_logloss"], r["C"]))
    beta_s = logistic(Ds, w, best["C"])
    beta = beta_s / scale
    if beta[0] <= 0:
        raise ValueError(f"the margin's coefficient {beta[0]} is not positive")
    gamma = beta[1:] / beta[0]
    return {"pairs": len(p), "lists": int(p["list"].nunique()), "molecules": int(p["molecule_id"].nunique()),
            "lists_by_table": {k: int(v) for k, v in p.groupby("table")["list"].nunique().items()},
            "weight_by_table": {k: round(float(v), 3) for k, v in p.groupby("table")["weight"].sum().items()},
            "scale": dict(zip(PAIR_COLUMNS, map(float, scale))), "cv": cv, "C": best["C"],
            "beta_scaled": dict(zip(PAIR_COLUMNS, map(float, beta_s))), "beta": dict(zip(PAIR_COLUMNS, map(float, beta))),
            "gamma": dict(zip(("cos", "cos_max", "cos_multi"), map(float, gamma))),
            "train_logloss": round(pair_logloss(Ds, w, beta_s), 6), "null_logloss": round(float(np.log(2)), 6),
            "margin_only_logloss": round(pair_logloss(Ds[:, :1], w, logistic(Ds[:, :1], w, best["C"])), 6)}


def config_of(gamma: dict, fit_record: str) -> dict:
    return {"kind": KIND, "columns": dict(ADJ_COLUMNS), "n_min": N_MIN, "weights": {k: float(v) for k, v in gamma.items()}, "fit": fit_record}


def uncentred(adj: Adjustment, margin, group, position, comps, F) -> np.ndarray:
    """For information: margin + gamma . g for every scored candidate of a group of two or more (no centring)."""
    centred = adj.table(margin, group, position, comps, F)
    out = np.asarray(margin, np.float64).copy()
    moved = centred != out
    scored = ~np.isnan(F[:, 0])
    g = adj.terms(F[scored])
    t = np.zeros(len(out))
    t[scored] = g[:, 0] * adj.gamma[0] + g[:, 1] * adj.gamma[1] + g[:, 2] * adj.gamma[2]
    # members of groups of two or more: the rows the centred form may move, plus those whose centred shift is exactly 0
    df = pd.DataFrame({"g": group, "c": comps, "s": scored})
    size = df[df["s"]].groupby(["g", "c"]).size()
    key = pd.MultiIndex.from_arrays([group, comps])
    member = scored & (size.reindex(key).fillna(0).to_numpy() >= 2)
    out[member] = out[member] + t[member]
    assert not (moved & ~member).any()
    return out


def groups_of_two(t, margin: np.ndarray, adjusted: np.ndarray, comps, F, rows_mask: np.ndarray) -> dict:
    """The class-2 lists' scored groups of exactly two members (rows of `t` under rows_mask): how often the adjustment
    reverses the trees' order, and for the groups holding the answer, which member comes first before and after."""
    scored = ~np.isnan(F[:, 0]) & rows_mask & (t.cond == "class2")
    d = pd.DataFrame({"g": t.group[scored], "c": comps[scored], "m": margin[scored], "a": adjusted[scored], "y": t.y[scored],
                      "pos": t.position[scored], "cos": F[scored, 0]})
    size = d.groupby(["g", "c"])["m"].transform("size")
    d = d[size == 2].sort_values(["g", "c", "pos"])
    first, second = d.groupby(["g", "c"]).nth(0), d.groupby(["g", "c"]).nth(1)
    first, second = first.reset_index(drop=True), second.reset_index(drop=True)
    before = np.where(first["m"].to_numpy() > second["m"].to_numpy(), 0, np.where(first["m"].to_numpy() < second["m"].to_numpy(), 1, 0))  # ties: S4's order
    after = np.where(first["a"].to_numpy() > second["a"].to_numpy(), 0, np.where(first["a"].to_numpy() < second["a"].to_numpy(), 1, 0))
    flip = before != after
    dm = np.abs(first["m"].to_numpy() - second["m"].to_numpy())
    da = (first["a"] - first["m"] - (second["a"] - second["m"])).abs().to_numpy()  # the adjustment's gap
    ans = first["y"].to_numpy() | second["y"].to_numpy()
    both = first["y"].to_numpy() & second["y"].to_numpy()
    one = ans & ~both
    ans_first_before = np.where(before == 0, first["y"], second["y"]).astype(bool)
    ans_first_after = np.where(after == 0, first["y"], second["y"]).astype(bool)
    return {"groups": int(len(first)), "reversed": int(flip.sum()), "share_reversed": round(float(flip.mean()), 4) if len(first) else None,
            "margin_gap_median": MR.r4(np.median(dm)) if len(dm) else None, "adjustment_gap_median": MR.r4(np.median(da)) if len(da) else None,
            "adjustment_gap_quartiles": [MR.r4(q) for q in np.percentile(da, [25, 75])] if len(da) else None,
            "with_one_answer": int(one.sum()), "answer_first_before": int((ans_first_before & one).sum()), "answer_first_after": int((ans_first_after & one).sum()),
            "answer_promoted": int((one & ~ans_first_before & ans_first_after).sum()), "answer_demoted": int((one & ans_first_before & ~ans_first_after).sum())}


def fit(label: str = STAGE1) -> dict:
    t0 = time.time()
    clean = tier2_clean()
    d = tier2_rows(label, clean)
    p = pairs_of(d)
    log(f"stage 2: {len(p):,} pairs in {p['list'].nunique():,} lists of {p['molecule_id'].nunique()} clean tier-2 molecules")
    full = fit_pairs(p)
    record = str(FIT.relative_to(ROOT))
    cfg = config_of(full["gamma"], record)
    log(f"  C {full['C']}, beta {full['beta']}, gamma {full['gamma']}")
    # the tier-2 out-of-fold reading on the clean molecules: stage 2 cross-fitted over stage 1's folds
    t2 = restrict(StackTier(2, False, [GLACIER]), clean)
    t2r = restrict(StackTier(2, True, [GLACIER], variant="resample"), clean)
    om = pd.read_parquet(TW_BUILD / f"oof_margins_{label}.parquet").set_index(["table", "condition", "molecule_id", "candidate_key"])["margin"]

    def margins(t, table):
        idx = pd.MultiIndex.from_arrays([np.full(t.n, table), t.cond, t.ids[t.mol], t.keys])
        v = om.reindex(idx).to_numpy(np.float64)
        if np.isnan(v).any():
            raise ValueError(f"{int(np.isnan(v).sum())} {table} rows without an out-of-fold margin")
        return v

    fold_of = FO.fold_of()
    res = {}
    cross = []
    for t, table in ((t2, "plain"), (t2r, "retier")):
        m = margins(t, table)
        F = np.column_stack([t.extra[c] for c in ADJ_COLUMNS.values()])
        scored = ~np.isnan(F[:, 0])
        comps = np.full(t.n, None, dtype=object)
        comps[scored] = MR.candidate_compositions(t.keys[scored])
        fold = np.array([fold_of[str(x)] for x in t.ids])[t.mol]
        adj_cv = m.copy()
        unc_cv = m.copy()
        for k in sorted(set(fold)):
            if table == "plain":
                pk = p[p["molecule_id"].map(fold_of) != k]
                fk = fit_pairs(pk)
                cross.append({"fold": int(k), "molecules": fk["molecules"], "C": fk["C"], "gamma": fk["gamma"]})
            fk_gamma = next(c["gamma"] for c in cross if c["fold"] == k)
            a = Adjustment(config_of(fk_gamma, record))
            r = fold == k
            adj_cv[r] = a.table(m[r], t.group[r], t.position[r], comps[r], F[r])
            unc_cv[r] = uncentred(a, m[r], t.group[r], t.position[r], comps[r], F[r])
        a_full = Adjustment(cfg)
        res[table] = {"t": t, "margin": m, "cv": adj_cv, "uncentred": unc_cv, "full": a_full.table(m, t.group, t.position, comps, F), "comps": comps, "F": F}
    rr = {k: MR.rr_by_condition(t2, MR.order_key(t2, res["plain"][k], VARIANT)) for k in ("margin", "cv", "uncentred")}
    rrr = {k: MR.rr_by_condition(t2r, MR.order_key(t2r, res["retier"][k], VARIANT))["class2"] for k in ("margin", "cv", "uncentred")}
    names = {"margin": "stage 1", "cv": "two-stage (stage 2 cross-fitted)", "uncentred": "uncentred (information)"}
    oof = {"molecules": len(t2.ids), "regrouped_molecules": len(t2r.ids),
           "readings": {names[k]: MR.reading(v, t2.ids) for k, v in rr.items()},
           "paired": {f"{names[k]} - stage 1": MR.paired_reading(rr[k], rr["margin"], t2.ids) for k in ("cv", "uncentred")},
           "regrouped_class2": {names[k]: {"mrr": MR.r4(v.mean()), "ci95": MR.interval(v)} for k, v in rrr.items()},
           "regrouped_paired": {f"{names[k]} - stage 1": MR.paired(rrr[k], rrr["margin"], t2r.ids) for k in ("cv", "uncentred")},
           "cross_fit": cross}
    two = {table: groups_of_two(r["t"], r["margin"], r["cv"], r["comps"], r["F"], np.ones(r["t"].n, bool)) for table, r in res.items()}
    eff = {"n = 1 (cos_max = cos)": MR.r4(full["gamma"]["cos"] + full["gamma"]["cos_max"]),
           "n >= 2, cos_max moving with cos": MR.r4(full["gamma"]["cos"] + full["gamma"]["cos_max"] + full["gamma"]["cos_multi"]),
           "n >= 2, mean cosine alone": MR.r4(full["gamma"]["cos"] + full["gamma"]["cos_multi"])}
    sd = pd.DataFrame({"g": t2.group, "m": res["plain"]["margin"], "c": t2.cond}).query("c == 'class2'").groupby("g")["m"].std()
    doc = {"git_commit": git_commit(), "stage1": label, "clean_tier2_molecules": len(clean), "design": {
               "pairs": "each (answer, non-answer rival) of the answer's group (one composition) among the GLACIER-scored candidates of a class-2 list",
               "lists": "the clean tier-2 molecules' plain class-2 lists and their resample regrouped lists",
               "list_weight": {"plain": 1.0, "retier": REGROUPED_LIST_WEIGHT}, "pair_weight": "list weight / (answers x rivals of the group)",
               "features": list(PAIR_COLUMNS), "n_min": N_MIN, "C_grid": list(C_GRID), "cv": "5-fold GroupKFold over molecules, mean held-out weighted log-loss"},
           "fit": full, "config": cfg,
           "per_unit_cosine": {"note": "the adjustment's gap per unit of cosine gap between two members, in stage-1 margin units", **eff},
           "stage1_margin_sd_within_class2_lists_oof": {"median": MR.r4(sd.median()), "quartiles": [MR.r4(q) for q in sd.quantile([0.25, 0.75])]},
           "tier2_out_of_fold_clean": oof, "groups_of_two_tier2_oof": two, "seconds": round(time.time() - t0, 1)}
    dump(doc, FIT)
    log(f"stage 2 fitted ({doc['seconds']} s): {json.dumps(oof['paired'])}")
    return doc


# ------------------------------------------------------------------------------------- stage 2, the second iteration

STAGE1_2, CONTROL_400 = "leakfree2", "leakfree400"
FIT2 = TW_RESULTS / "adjust_fit2.json"
PAIR2_COLUMNS = ("d_z", "d_cos_max")
LIST_WEIGHT2 = {"class2": 1.0, "class1": 0.25 / CLASS2, "retier": REGROUPED_LIST_WEIGHT}  # 1, 0.125 per class-1 condition, 0.25


def list_weight2(table: pd.Series, condition: pd.Series) -> np.ndarray:
    return np.where(table == "retier", LIST_WEIGHT2["retier"], np.where(condition == "class2", LIST_WEIGHT2["class2"], LIST_WEIGHT2["class1"]))


def pairs_of2(d: pd.DataFrame, conditions=None) -> pd.DataFrame:
    """The second iteration's pairs: every list of `d` (tier2_rows; all five plain conditions and the regrouped lists, or
    those of `conditions`), the margin standardised within the list over all its rows (population SD; lists with SD 0
    left out), each (answer, non-answer rival) of the answer's group among the scored candidates, (dz, d cos_max), the
    list's weight (LIST_WEIGHT2) over answers x rivals."""
    d = d.copy()
    if conditions is not None:
        d = d[d["condition"].isin(conditions)]
    mu = d.groupby("list")["margin"].transform("mean")
    sd = d.groupby("list")["margin"].transform(lambda v: float(np.std(v.to_numpy(np.float64))))
    d = d[sd > 0]
    d["z"] = (d["margin"] - mu[sd > 0]) / sd[sd > 0]
    s_ = d[d[ADJ_COLUMNS["cos"]].notna()]
    keys = ["list", "table", "condition", "molecule_id", "composition"]
    cols = ["z", ADJ_COLUMNS["cos_max"], "candidate_key"]
    a, r = s_[s_["is_answer"]][keys + cols], s_[~s_["is_answer"]][keys + cols]
    p = a.merge(r, on=keys, suffixes=("_a", "_r"))
    if p.empty:
        return p
    na = p.groupby("list")["candidate_key_a"].transform("nunique")
    nr = p.groupby("list")["candidate_key_r"].transform("nunique")
    p["weight"] = list_weight2(p["table"], p["condition"]) / (na * nr)
    p["d_z"] = p["z_a"] - p["z_r"]
    p["d_cos_max"] = p[f"{ADJ_COLUMNS['cos_max']}_a"] - p[f"{ADJ_COLUMNS['cos_max']}_r"]
    return p


def fit_pairs_on(p: pd.DataFrame, cols=PAIR2_COLUMNS, n_splits: int = 5) -> dict:
    """fit_pairs on the columns `cols` (the first is the margin's): scale, C by GroupKFold over molecules, refit, gamma."""
    from sklearn.model_selection import GroupKFold
    D = p[list(cols)].to_numpy(np.float64)
    w = p["weight"].to_numpy(np.float64)
    scale = np.sqrt((w[:, None] * D ** 2).sum(axis=0) / w.sum())
    if not (scale > 0).all():
        raise ValueError(f"a pair column without spread: {dict(zip(cols, scale))}")
    Ds = D / scale
    splits = list(GroupKFold(n_splits=n_splits).split(Ds, groups=p["molecule_id"].to_numpy()))
    cv = []
    for C in C_GRID:
        losses = [pair_logloss(Ds[te], w[te], logistic(Ds[tr], w[tr], C)) for tr, te in splits]
        cv.append({"C": C, "heldout_logloss": round(float(np.mean(losses)), 6)})
    best = min(cv, key=lambda r: (r["heldout_logloss"], r["C"]))
    beta_s = logistic(Ds, w, best["C"])
    beta = beta_s / scale
    if beta[0] <= 0:
        raise ValueError(f"the margin's coefficient {beta[0]} is not positive")
    return {"pairs": len(p), "lists": int(p["list"].nunique()), "molecules": int(p["molecule_id"].nunique()),
            "lists_by_kind": {k: int(v) for k, v in p.assign(kind=np.where(p["table"] == "retier", "regrouped", p["condition"])).groupby("kind")["list"].nunique().items()},
            "weight_by_kind": {k: round(float(v), 3) for k, v in p.assign(kind=np.where(p["table"] == "retier", "regrouped", p["condition"])).groupby("kind")["weight"].sum().items()},
            "scale": dict(zip(cols, map(float, scale))), "cv": cv, "C": best["C"], "beta": dict(zip(cols, map(float, beta))),
            "gamma": float(beta[1] / beta[0]), "train_logloss": round(pair_logloss(Ds, w, beta_s), 6),
            "margin_only_logloss": round(pair_logloss(Ds[:, :1], w, logistic(Ds[:, :1], w, best["C"])), 6)}


def config2_of(gamma: float, fit_record: str) -> dict:
    return {"kind": KIND, "columns": dict(ADJ_COLUMNS), "n_min": N_MIN, "weights": {"cos": 0.0, "cos_max": float(gamma), "cos_multi": 0.0},
            "margin_scale": "list_sd", "fit": fit_record}


def fit2(label: str = STAGE1_2) -> dict:
    t0 = time.time()
    clean = tier2_clean()
    d = tier2_rows(label, clean)
    p = pairs_of2(d)
    log(f"stage 2 (second): {len(p):,} pairs in {p['list'].nunique():,} lists of {p['molecule_id'].nunique()} clean tier-2 molecules")
    full = fit_pairs_on(p)
    record = str(FIT2.relative_to(ROOT))
    cfg = config2_of(full["gamma"], record)
    log(f"  C {full['C']}, beta {full['beta']}, gamma {full['gamma']:.4f}")
    info = {"class-1 lists only": fit_pairs_on(pairs_of2(d, ("class1", "class1_k1", "class1_k3", "class1_k10"))),
            "class-2 and regrouped lists only": fit_pairs_on(pairs_of2(d[(d["condition"] == "class2")]))}
    info = {k: {kk: v[kk] for kk in ("pairs", "lists", "C", "gamma", "beta")} for k, v in info.items()}
    # the tier-2 out-of-fold reading on the clean molecules, stage 2 cross-fitted over stage 1's folds
    t2 = restrict(StackTier(2, False, [GLACIER]), clean)
    t2r = restrict(StackTier(2, True, [GLACIER], variant="resample"), clean)
    om = pd.read_parquet(TW_BUILD / f"oof_margins_{label}.parquet").set_index(["table", "condition", "molecule_id", "candidate_key"])["margin"]
    fold_of = FO.fold_of()
    cross, res = [], {}
    for k in sorted(set(fold_of[m] for m in clean)):
        fk = fit_pairs_on(p[p["molecule_id"].map(fold_of) != k])
        cross.append({"fold": int(k), "molecules": fk["molecules"], "C": fk["C"], "gamma": fk["gamma"]})
    for t, table in ((t2, "plain"), (t2r, "retier")):
        idx = pd.MultiIndex.from_arrays([np.full(t.n, table), t.cond, t.ids[t.mol], t.keys])
        m = om.reindex(idx).to_numpy(np.float64)
        if np.isnan(m).any():
            raise ValueError(f"{int(np.isnan(m).sum())} {table} rows without an out-of-fold margin")
        F = np.column_stack([t.extra[c] for c in ADJ_COLUMNS.values()])
        scored = ~np.isnan(F[:, 0])
        comps = np.full(t.n, None, dtype=object)
        comps[scored] = MR.candidate_compositions(t.keys[scored])
        fold = np.array([fold_of[str(x)] for x in t.ids])[t.mol]
        adj = m.copy()
        for c in cross:
            r = fold == c["fold"]
            adj[r] = Adjustment(config2_of(c["gamma"], record)).table(m[r], t.group[r], t.position[r], comps[r], F[r])
        res[table] = {"t": t, "margin": m, "cv": adj, "comps": comps, "F": F}
    rr = {k: MR.rr_by_condition(t2, MR.order_key(t2, res["plain"][k], VARIANT)) for k in ("margin", "cv")}
    rrr = {k: MR.rr_by_condition(t2r, MR.order_key(t2r, res["retier"][k], VARIANT))["class2"] for k in ("margin", "cv")}
    names = {"margin": "stage 1", "cv": "two-stage (stage 2 cross-fitted)"}
    gam = [c["gamma"] for c in cross]
    doc = {"git_commit": git_commit(), "stage1": label, "clean_tier2_molecules": len(clean),
           "design": {"term": "glacier_cos_max difference, one weight", "margin": "standardised within each list (population SD over all its rows)",
                      "lists": "class-1 (four conditions), class-2 and regrouped lists of the clean tier-2 molecules", "list_weight": LIST_WEIGHT2,
                      "pair_weight": "list weight / (answers x rivals of the group)", "features": list(PAIR2_COLUMNS), "C_grid": list(C_GRID),
                      "cv": "5-fold GroupKFold over molecules, mean held-out weighted log-loss"},
           "fit": full, "config": cfg, "gamma": full["gamma"], "gamma_cross_fit_range": [min(gam), max(gam)], "cross_fit": cross,
           "information_only": info,
           "tier2_out_of_fold_clean": {"molecules": len(t2.ids), "regrouped_molecules": len(t2r.ids),
                                       "readings": {names[k]: MR.reading(v, t2.ids) for k, v in rr.items()},
                                       "paired": {"two-stage (stage 2 cross-fitted) - stage 1": MR.paired_reading(rr["cv"], rr["margin"], t2.ids)},
                                       "regrouped_class2": {names[k]: {"mrr": MR.r4(v.mean()), "ci95": MR.interval(v)} for k, v in rrr.items()},
                                       "regrouped_paired": {"two-stage (stage 2 cross-fitted) - stage 1": MR.paired(rrr["cv"], rrr["margin"], t2r.ids)}},
           "groups_of_two_tier2_oof": {table: groups_of_two(r["t"], r["margin"], r["cv"], r["comps"], r["F"], np.ones(r["t"].n, bool)) for table, r in res.items()},
           "seconds": round(time.time() - t0, 1)}
    dump(doc, FIT2)
    log(f"stage 2 (second) fitted ({doc['seconds']} s): gamma {full['gamma']:.4f}, cross-fit {doc['gamma_cross_fit_range']}; "
        f"{json.dumps(doc['tier2_out_of_fold_clean']['paired'])}; regrouped {doc['tier2_out_of_fold_clean']['regrouped_paired']}")
    return doc


def read2() -> dict:
    """The second iteration's tier-1 read (the README's second rule): read() with the second model and adjustment, beside
    the first iteration's orders and the control. results/rankers/twostage/read2.json and .md."""
    t0 = time.time()
    keep = read_ids(regroup.DEV_GLACIER_CLEAN)
    if keep & RL.final_slice_ids():
        raise SystemExit("the keep ids hold final-slice molecules")
    scorers = ["frag2", GLACIER, "analogue"]
    t1 = restrict(StackTier(1, False, scorers), keep)
    t1r = restrict(StackTier(1, True, scorers), keep)
    cfg1, cfg2 = json.loads(FIT.read_text())["config"], json.loads(FIT2.read_text())["config"]
    models = {"combined3": "combined3", "stage 1": STAGE1_2, "plain twin": PLAIN, "stage 1 (first)": STAGE1, "stage 1 (400 control)": CONTROL_400}
    models = {k: TreeModel.read(ROOT / "predict" / f"rerank_model_{v}.json") for k, v in models.items()}

    def orders(t):
        s_ = {k: m.raw(t.matrix(m.features)).astype(np.float64) for k, m in models.items()}
        s_["two-stage"] = MR.adjusted_score(t, s_["stage 1"], cfg2)
        s_["two-stage (first)"] = MR.adjusted_score(t, s_["stage 1 (first)"], cfg1)
        return {k: s_[k] for k in ("two-stage", "combined3", "stage 1", "plain twin", "stage 1 (first)", "stage 1 (400 control)", "two-stage (first)")}

    s1, s1r = orders(t1), orders(t1r)
    rr = {k: MR.rr_by_condition(t1, MR.order_key(t1, v, VARIANT)) for k, v in s1.items()}
    rrr = {k: MR.rr_by_condition(t1r, MR.order_key(t1r, v, VARIANT))["class2"] for k, v in s1r.items()}
    dev, devr = RL.dev_mask(t1.ids), RL.dev_mask(t1r.ids)
    if not (dev.all() and devr.all()):
        raise SystemExit("a final-slice molecule among the tables' molecules")
    pairs = [("two-stage", "combined3"), ("two-stage", "stage 1"), ("stage 1", "plain twin"), ("stage 1", "combined3"),
             ("stage 1", "stage 1 (first)"), ("stage 1 (first)", "stage 1 (400 control)"), ("stage 1", "stage 1 (400 control)"), ("two-stage", "two-stage (first)")]
    real = RL.realistic(rr, t1.ids, RL.group_masks(t1.ids), dev, rrr, t1r.ids, devr, pairs, RL.DEV_NOTE)
    masks = RL.group_masks(t1.ids)
    doc = {"git_commit": git_commit(), "iteration": 2, "keep_ids": str(regroup.DEV_GLACIER_CLEAN.relative_to(ROOT)), "set": RL.DEV_NOTE,
           "final_slice": RL.final_slice_info(), "molecules": {"tier1": len(t1.ids), "regrouped": len(t1r.ids), **{g: int(m.sum()) for g, m in masks.items()}},
           "orders": {"two-stage": f"predict/rerank_model_{STAGE1_2}.json + rerank.adjust ({str(FIT2.relative_to(ROOT))})",
                      "combined3": "predict/rerank_model_combined3.json (shipped)", "stage 1": f"predict/rerank_model_{STAGE1_2}.json",
                      "plain twin": f"predict/rerank_model_{PLAIN}.json", "stage 1 (first)": f"predict/rerank_model_{STAGE1}.json",
                      "stage 1 (400 control)": f"predict/rerank_model_{CONTROL_400}.json",
                      "two-stage (first)": f"predict/rerank_model_{STAGE1}.json + {str(FIT.relative_to(ROOT))}"},
           "adjust": cfg2, "realistic": real, "rule": rule(real, "two-stage - combined3"),
           "tier1_all_conditions": {k: MR.reading(v, t1.ids, with_intervals=False) for k, v in rr.items()}}
    # label-free: what the second adjustment moved, its groups of two
    F = np.column_stack([t1.extra[c] for c in ADJ_COLUMNS.values()])
    changed = s1["two-stage"] != s1["stage 1"]
    doc["moved"] = {"class2_rows_moved": int((changed & (t1.cond == "class2")).sum()), "class1_rows_moved": int((changed & (t1.cond != "class2")).sum())}
    comps = np.full(t1.n, None, dtype=object)
    sc = ~np.isnan(F[:, 0])
    comps[sc] = MR.candidate_compositions(t1.keys[sc])
    x = pd.DataFrame({"g": t1.group, "c": comps, "pos": t1.position, "m": s1["stage 1"], "a": s1["two-stage"]})[sc & (t1.cond == "class2")]
    x = x[x.groupby(["g", "c"])["m"].transform("size") == 2].sort_values(["g", "c", "pos"])
    f_, s_ = x.iloc[0::2].reset_index(drop=True), x.iloc[1::2].reset_index(drop=True)
    doc["groups_of_two_tier1_dev_label_free"] = {"groups": int(len(f_)), "reversed": int(((f_["m"] >= s_["m"]) != (f_["a"] >= s_["a"])).sum())}
    rs = MERGE_BUILD / "rerank_t1_retier_resample.parquet"
    have = rs.exists() and all(score_path(x_, 1, True, None, "resample").exists() for x_ in scorers)
    doc["regrouped_resample"] = {"table": str(rs.relative_to(ROOT)), "present": bool(rs.exists()), "score_tables_present": bool(have)}
    if have:
        t1s = restrict(StackTier(1, True, scorers, variant="resample"), keep)
        ss = orders(t1s)
        rrs = {k: MR.rr_by_condition(t1s, MR.order_key(t1s, v, VARIANT))["class2"] for k, v in ss.items()}
        doc["regrouped_resample"].update({"n": len(t1s.ids), "mrr": {k: {"mrr": MR.r4(v.mean()), "ci95": MR.interval(v)} for k, v in rrs.items()},
                                          "paired": {f"{a} - {b}": RL.with_width(MR.paired(rrs[a], rrs[b], t1s.ids)) for a, b in pairs}})
    doc["seconds"] = round(time.time() - t0, 1)
    md = markdown(doc).replace("# Two-stage re-ranker on tier 1", "# Two-stage re-ranker on tier 1, second iteration", 1)
    RL.write_record(doc, TW_RESULTS / "read2", md)
    print(md)
    return doc


# ---------------------------------------------------------------------------------------------------------- the read

def rule(real: dict, name: str) -> dict:
    p = real["paired"][name]
    wa, c1, rg = p[RL.CLASS2A], p[RL.CLASS1], p[RL.REGROUPED]
    out = {"would-be A class2 >= -0.01": {"difference": wa["difference"], "ci95": wa["ci95"], "holds": wa["difference"] >= -0.01},
           "class1 (refs >= 1) >= -0.01": {"difference": c1["difference"], "ci95": c1["ci95"], "holds": c1["difference"] >= -0.01},
           "regrouped class2 >= +0.05, interval above 0": {"difference": rg["difference"], "ci95": rg["ci95"], "holds": rg["difference"] >= 0.05 and rg["ci95"][0] > 0}}
    out["candidate"] = all(v["holds"] for v in out.values())
    return out


def read() -> dict:
    t0 = time.time()
    keep = read_ids(regroup.DEV_GLACIER_CLEAN)
    if keep & RL.final_slice_ids():
        raise SystemExit("the keep ids hold final-slice molecules")
    scorers = ["frag2", GLACIER, "analogue"]
    t1 = restrict(StackTier(1, False, scorers), keep)
    t1r = restrict(StackTier(1, True, scorers), keep)
    cfg = json.loads(FIT.read_text())["config"]
    models = {"combined3": TreeModel.read(ROOT / "predict" / "rerank_model_combined3.json"), "stage 1": TreeModel.read(ROOT / "predict" / f"rerank_model_{STAGE1}.json"),
              "plain twin": TreeModel.read(ROOT / "predict" / f"rerank_model_{PLAIN}.json")}

    def orders(t):
        s = {k: m.raw(t.matrix(m.features)).astype(np.float64) for k, m in models.items()}
        s["two-stage"] = MR.adjusted_score(t, s["stage 1"], cfg)
        return {k: s[k] for k in ("two-stage", "combined3", "stage 1", "plain twin")}

    s1, s1r = orders(t1), orders(t1r)
    rr = {k: MR.rr_by_condition(t1, MR.order_key(t1, v, VARIANT)) for k, v in s1.items()}
    rrr = {k: MR.rr_by_condition(t1r, MR.order_key(t1r, v, VARIANT))["class2"] for k, v in s1r.items()}
    dev, devr = RL.dev_mask(t1.ids), RL.dev_mask(t1r.ids)
    if not (dev.all() and devr.all()):
        raise SystemExit("a final-slice molecule among the tables' molecules")
    masks = RL.group_masks(t1.ids)
    pairs = [("two-stage", "combined3"), ("two-stage", "stage 1"), ("stage 1", "plain twin"), ("stage 1", "combined3")]
    real = RL.realistic(rr, t1.ids, masks, dev, rrr, t1r.ids, devr, pairs, RL.DEV_NOTE)
    doc = {"git_commit": git_commit(), "keep_ids": str(regroup.DEV_GLACIER_CLEAN.relative_to(ROOT)), "set": RL.DEV_NOTE, "final_slice": RL.final_slice_info(),
           "molecules": {"tier1": len(t1.ids), "regrouped": len(t1r.ids), **{g: int(m.sum()) for g, m in masks.items()}},
           "orders": {"two-stage": f"predict/rerank_model_{STAGE1}.json + rerank.adjust ({str(FIT.relative_to(ROOT))})", "combined3": "predict/rerank_model_combined3.json (shipped)",
                      "stage 1": f"predict/rerank_model_{STAGE1}.json", "plain twin": f"predict/rerank_model_{PLAIN}.json"},
           "adjust": cfg, "realistic": real, "rule": rule(real, "two-stage - combined3"),
           "tier1_all_conditions": {k: MR.reading(v, t1.ids, with_intervals=False) for k, v in rr.items()}}
    # what the adjustment moved on tier 1 (label-free): the scored rows and the lists whose order changed
    F = np.column_stack([t1.extra[c] for c in ADJ_COLUMNS.values()])
    changed = s1["two-stage"] != s1["stage 1"]
    doc["moved"] = {"class2_rows_scored": int((~np.isnan(F[:, 0]) & (t1.cond == "class2")).sum()), "class2_rows_moved": int((changed & (t1.cond == "class2")).sum()),
                    "class2_lists_with_a_moved_row": int(len(set(t1.group[changed & (t1.cond == "class2")]))), "class2_lists": int(len(set(t1.group[t1.cond == "class2"])))}
    sd = pd.DataFrame({"g": t1.group, "m": s1["stage 1"], "c": t1.cond}).query("c == 'class2'").groupby("g")["m"].std()
    doc["stage1_margin_sd_within_class2_lists_tier1_refit"] = {"median": MR.r4(sd.median()), "quartiles": [MR.r4(q) for q in sd.quantile([0.25, 0.75])]}
    # the regrouped resample table of the rankers-regroup2 branch, when it and its score tables exist
    rs = MERGE_BUILD / "rerank_t1_retier_resample.parquet"
    have = rs.exists() and all(score_path(s, 1, True, None, "resample").exists() for s in scorers)
    doc["regrouped_resample"] = {"table": str(rs.relative_to(ROOT)), "present": bool(rs.exists()), "score_tables_present": bool(have)}
    if have:
        t1s = restrict(StackTier(1, True, scorers, variant="resample"), keep)
        ss = orders(t1s)
        rrs = {k: MR.rr_by_condition(t1s, MR.order_key(t1s, v, VARIANT))["class2"] for k, v in ss.items()}
        doc["regrouped_resample"].update({"n": len(t1s.ids), "mrr": {k: {"mrr": MR.r4(v.mean()), "ci95": MR.interval(v)} for k, v in rrs.items()},
                                          "paired": {f"{a} - {b}": RL.with_width(MR.paired(rrs[a], rrs[b], t1s.ids)) for a, b in pairs}})
    doc["seconds"] = round(time.time() - t0, 1)
    out = TW_RESULTS / "read"
    RL.write_record(doc, out, markdown(doc))
    print(markdown(doc))
    return doc


def markdown(doc: dict) -> str:
    f = lambda d: f"{d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"  # noqa: E731
    mol = doc["molecules"]
    L = [f"# Two-stage re-ranker on tier 1 (GLACIER-clean dev set)", "",
         f"Code {doc['git_commit']}; {doc['keep_ids']}: tier 1 {mol['tier1']} molecules, regrouped {mol['regrouped']}; {doc['set']} "
         f"({doc['final_slice']['n']} molecules, md5 {doc['final_slice']['md5']}). Orders: " + "; ".join(f"{k}: {v}" for k, v in doc["orders"].items()) + ".", ""]
    L += RL.markdown(doc["realistic"], "Headline: the realistic readings") + [""]
    L += ["| rule (two-stage - combined3) | difference | holds |", "|---|---|---|"]
    for k, v in doc["rule"].items():
        if k != "candidate":
            L.append(f"| {k} | {f(v)} | {'yes' if v['holds'] else 'no'} |")
    L += ["", f"**Candidate: {'yes' if doc['rule']['candidate'] else 'no'}.**", ""]
    rs = doc["regrouped_resample"]
    if "paired" in rs:
        L += [f"Regrouped resample table ({rs['table']}, n = {rs['n']}): " + ", ".join(f"{k} {v['mrr']}" for k, v in rs["mrr"].items()) + "; "
              + "; ".join(f"{k} {f(v)}" for k, v in rs["paired"].items()) + "."]
    else:
        L += [f"Regrouped resample table ({rs['table']}): not read (table present {rs['present']}, score tables present {rs['score_tables_present']})."]
    L += ["", "| tier 1, all conditions (MRR@25) | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 (" + RL.SECONDARY + ") |", "|---|---|---|---|---|---|---|"]
    for k, v in doc["tier1_all_conditions"].items():
        c = v["conditions"]
        L.append(f"| {k} | " + " | ".join(str(c[x]["mrr"]) for x in ("class1", "class1_k1", "class1_k3", "class1_k10", "class2")) + f" | {v['mixes']['20/40/40']['mrr']} |")
    return "\n".join(L)


def diagnose(labels: list[str]) -> dict:
    """Information only, after the read (no decision): exported models (predict/rerank_model_<label>.json, their scorers
    from the export's meta) read beside stage 1, its plain twin and combined3 on read's molecules, the realistic
    readings and the pairs of each against stage 1 and its twin. results/rankers/twostage/diagnose.json and .md."""
    keep = read_ids(regroup.DEV_GLACIER_CLEAN)
    if keep & RL.final_slice_ids():
        raise SystemExit("the keep ids hold final-slice molecules")
    scorers = ["frag2", GLACIER, "analogue"]
    t1 = restrict(StackTier(1, False, scorers), keep)
    t1r = restrict(StackTier(1, True, scorers), keep)
    models = {"stage 1": STAGE1, "plain twin": PLAIN, "combined3": "combined3", **{k: k for k in labels}}
    rr, rrr = {}, {}
    for name, label in models.items():
        m, _ = regroup.model_of(label)
        rr[name] = MR.rr_by_condition(t1, MR.order_key(t1, m.raw(t1.matrix(m.features)).astype(np.float64), VARIANT))
        rrr[name] = MR.rr_by_condition(t1r, MR.order_key(t1r, m.raw(t1r.matrix(m.features)).astype(np.float64), VARIANT))["class2"]
    pairs = [(k, o) for k in labels for o in ("stage 1", "plain twin", "combined3")]
    real = RL.realistic(rr, t1.ids, RL.group_masks(t1.ids), RL.dev_mask(t1.ids), rrr, t1r.ids, RL.dev_mask(t1r.ids), pairs, RL.DEV_NOTE)
    rounds = {name: TreeModel.read(ROOT / "predict" / f"rerank_model_{label}.json").doc.get("meta", {}).get("rounds") for name, label in models.items()}
    doc = {"git_commit": git_commit(), "note": "information only, read after the decision of read.json; no decision depends on it",
           "keep_ids": str(regroup.DEV_GLACIER_CLEAN.relative_to(ROOT)), "models": {k: f"predict/rerank_model_{v}.json" for k, v in models.items()},
           "rounds": rounds, "realistic": real}
    RL.write_record(doc, TW_RESULTS / "diagnose", "\n".join([f"# Diagnostic readings beside the two-stage read (information only)", "",
                    f"Code {doc['git_commit']}; {doc['keep_ids']}; rounds {rounds}.", ""] + RL.markdown(real, "Realistic readings")))
    print(json.dumps(real["paired"], indent=1))
    return doc


def parity(iteration: int = 1) -> dict:
    """The second stage's two paths on real rows, label-free: predict.adjust.Adjustment.lists (serving: each list's keys
    in S4's order, compositions from the pool SMILES) against benchmark.merge_rerank.adjusted_score (the table mirror:
    compositions from the tables), on stage 1's margins of every tier-1 dev row (all conditions; the final slice left out)
    and of the regrouped table's. A stand-in for the end-to-end skew check where the variant is not registered.
    results/rankers/twostage/parity.json."""
    from predict.scorers import load
    from rankers.common import key_smiles
    fit_path, label = (FIT, STAGE1) if iteration == 1 else (FIT2, STAGE1_2)
    cfg = json.loads(fit_path.read_text())["config"]
    adj = Adjustment(cfg)
    m = TreeModel.read(ROOT / "predict" / f"rerank_model_{label}.json")
    smiles = key_smiles()
    scorers = [*SCORERS, GLACIER]
    feats = tuple(FEATURES) + tuple(c for name in scorers for c in load(name).columns)  # the variant's columns, in rerank.extra's order
    out = {"git_commit": git_commit(), "config": cfg["weights"], "tables": {}}
    for name, retier in (("t1", False), ("t1_retier", True)):
        t = StackTier(1, retier, scorers)
        t = restrict(t, set(t.ids[RL.dev_mask(t.ids)]))
        margin = m.raw(t.matrix(m.features)).astype(np.float64)
        mirror = MR.adjusted_score(t, margin, cfg)
        o = np.lexsort((t.position, t.group))
        g = t.group[o]
        cuts = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
        keys_of = [list(t.keys[o[a:b]]) for a, b in zip(cuts[:-1], cuts[1:])]
        served = np.empty(t.n)
        served[o] = adj.lists(margin[o], t.matrix(feats)[o], feats, keys_of, smiles.__getitem__)
        diff = served != mirror
        out["tables"][name] = {"rows": int(t.n), "lists": len(keys_of), "rows_moved": int((mirror != margin).sum()), "rows_differing": int(diff.sum()),
                               "max_abs_difference": float(np.abs(served - mirror).max()) if t.n else 0.0}
        log(f"parity {name}: {out['tables'][name]}")
    out["pass"] = all(v["rows_differing"] == 0 for v in out["tables"].values())
    out["iteration"] = iteration
    dump(out, TW_RESULTS / ("parity.json" if iteration == 1 else "parity2.json"))
    return out


def columns() -> dict:
    """Label-free facts about the GLACIER columns the second stage reads, on the class-2 rows of tier 2 (all molecules)
    and of the tier-1 dev set (the final slice left out): scored rows, groups by size, glacier_n within groups,
    glacier_cos_z in groups of two, equal and zero cosines, the first-40 rows with a same-composition rival that have no
    value; and on the tier-1 dev set, the groups of two the fitted adjustment reverses against stage 1's order.
    results/rankers/twostage/glacier_columns.json."""
    cfg = json.loads(FIT.read_text())["config"]
    adj = Adjustment(cfg)
    m = TreeModel.read(ROOT / "predict" / f"rerank_model_{STAGE1}.json")
    out = {"git_commit": git_commit(), "tables": {}}
    for tier in (2, 1):
        t = StackTier(tier, False, [*SCORERS, GLACIER])
        if tier == 1:
            t = restrict(t, set(t.ids[RL.dev_mask(t.ids)]))
        c2 = t.cond == "class2"
        F = np.column_stack([t.extra[c] for c in ("glacier_cos", "glacier_cos_max", "glacier_n", "glacier_cos_z", "glacier_na_cos")])
        comps = MR.candidate_compositions(t.keys)
        d = pd.DataFrame({"g": t.group, "c": comps, "pos": t.position, "cos": F[:, 0], "n": F[:, 2], "z": F[:, 3], "na": F[:, 4]})[c2]
        s_ = d[d["cos"].notna()]
        size = s_.groupby(["g", "c"])["cos"].transform("size")
        n_values = s_.groupby(["g", "c"])["n"].nunique()
        two = s_[size == 2]
        f40 = d[d["pos"] <= 40]
        rival = f40.groupby(["g", "c"])["pos"].transform("size") >= 2
        rec = {"molecules": len(t.ids), "class2_rows": int(c2.sum()), "scored_rows": int(len(s_)), "max_scored_position": int(s_["pos"].max()),
               "scored_groups_by_size": {str(k): int(v) for k, v in s_.groupby(["g", "c"]).size().value_counts().sort_index().items() if k <= 5},
               "scored_groups": int(len(n_values)), "singleton_groups": int((s_.groupby(["g", "c"]).size() == 1).sum()),
               "groups_with_two_values_of_glacier_n": int((n_values > 1).sum()),
               "groups_of_two": int(len(two) // 2), "groups_of_two_abs_z_values": sorted({round(float(v), 6) for v in two["z"].abs()}),
               "groups_of_two_with_equal_cosines": int((two.groupby(["g", "c"])["cos"].nunique() == 1).sum()),
               "rows_with_cosine_0": int((s_["cos"] == 0).sum()),
               "first40_rows_with_a_rival": int(rival.sum()), "of_them_without_glacier_cos": int((rival & f40["cos"].isna()).sum()),
               "of_them_with_only_the_na_column": int((rival & f40["cos"].isna() & f40["na"].notna()).sum())}
        if tier == 1:
            margin = m.raw(t.matrix(m.features)).astype(np.float64)
            a = MR.adjusted_score(t, margin, cfg)
            x = pd.DataFrame({"g": t.group, "c": comps, "pos": t.position, "m": margin, "a": a, "cos": F[:, 0]})[c2 & ~np.isnan(F[:, 0])]
            x = x[x.groupby(["g", "c"])["m"].transform("size") == 2].sort_values(["g", "c", "pos"])
            first, second = x.iloc[0::2].reset_index(drop=True), x.iloc[1::2].reset_index(drop=True)
            before = first["m"].to_numpy() >= second["m"].to_numpy()
            after = first["a"].to_numpy() >= second["a"].to_numpy()
            gap = np.abs((first["a"] - first["m"]) - (second["a"] - second["m"])).to_numpy()
            rec["groups_of_two_reversed_by_the_adjustment"] = {"groups": int(len(first)), "reversed": int((before != after).sum()),
                                                               "adjustment_gap_median": MR.r4(np.median(gap)), "margin_gap_median": MR.r4(np.median(np.abs(first["m"] - second["m"])))}
        out["tables"]["tier2 (all)" if tier == 2 else "tier1 (dev set)"] = rec
        log(f"columns tier {tier}: {rec}")
    # the tables' composition against the GLACIER scorer's composition of the key's SMILES, on every scored row
    from predict.scorers.glacier._scorer import composition as glacier_composition
    from rankers.common import key_smiles
    smi = key_smiles()
    out["compositions"] = {}
    for name, retier, variant in (("t1", False, None), ("t2", False, None), ("t1_retier", True, None), ("t2_retier_resample", True, "resample"),
                                  ("t1_retier_resample", True, "resample")):
        tier = int(name[1])
        tab, sp = MERGE_BUILD / f"rerank_{name}.parquet", score_path(GLACIER, tier, retier, None, variant)
        if not (tab.exists() and sp.exists()):
            out["compositions"][name] = "table or GLACIER score table missing"
            continue
        t = pd.read_parquet(tab, columns=["condition", "molecule_id", "candidate_key", "composition"])
        lack = sorted(set(t["candidate_key"].astype(str)) - set(smi))
        if lack:  # keys the shared SMILES cache lacks: read from the pool, written nowhere (regroup.key_smiles would cache them under its directory)
            import pyarrow.parquet as pq
            from rankers.common import POOL
            got = pq.read_table(POOL, columns=["molecule_key", "smiles"], filters=[("molecule_key", "in", lack)]).to_pandas().drop_duplicates("molecule_key")
            smi = {**smi, **dict(zip(got["molecule_key"], got["smiles"]))}
        g = pd.read_parquet(sp, columns=["condition", "molecule_id", "candidate_key", "glacier_cos"])
        for x in (t, g):
            x["molecule_id"] = x["molecule_id"].astype(str)
        x = t.merge(g, on=["condition", "molecule_id", "candidate_key"], how="left", validate="1:1")
        pairs = x[x["glacier_cos"].notna()][["candidate_key", "composition"]].drop_duplicates()
        missing = int((~pairs["candidate_key"].isin(list(smi))).sum())
        ok = pairs[pairs["candidate_key"].isin(list(smi))]
        comp = {k: glacier_composition(smi[k]) for k in ok["candidate_key"].unique()}
        out["compositions"][name] = {"scored_key_composition_pairs": int(len(pairs)), "keys_without_smiles": missing,
                                     "mismatches": int((ok["candidate_key"].map(comp) != ok["composition"]).sum())}
        log(f"compositions {name}: {out['compositions'][name]}")
    dump(out, TW_RESULTS / "glacier_columns.json")
    return out


# ------------------------------------------------------------------------------------------------------- register

def register(iteration: int = 2) -> str:
    """predict/merge_params.json with merge_rerank_leakfree_glacier: combined3's settings and kaggle block, stage 1's
    trees, the extra scorers frag2, analogue and glacier, and the fitted rerank.adjust, of the given iteration (refused
    unless its read made it a candidate)."""
    read_path, fit_path, label = (TW_RESULTS / "read.json", FIT, STAGE1) if iteration == 1 else (TW_RESULTS / "read2.json", FIT2, STAGE1_2)
    doc = json.loads(read_path.read_text())
    if not doc["rule"]["candidate"]:
        raise SystemExit("the two-stage model is not a candidate under the rule: not registered")
    params = json.loads(PARAMS.read_text())
    cfg = json.loads(json.dumps(params["variants"]["merge_rerank_combined3"]))
    cfg["submission"] = "merge_rerank + frag2+analogue trees on all of tier 2 with the regrouped lists, then GLACIER inside same-formula groups (results/rankers/twostage/README.md)"
    cfg["rerank"] = {**cfg["rerank"], "model": f"rerank_model_{label}.json", "extra": [*SCORERS, GLACIER], "adjust": json.loads(fit_path.read_text())["config"]}
    params["variants"][METHOD] = cfg
    PARAMS.write_text(json.dumps(params, indent=2) + "\n")
    return METHOD


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("stage1")
    s1.add_argument("--label", required=True)
    s1.add_argument("--plain", action="store_true", help="the plain twin: the regrouped lists read out of fold, not trained on")
    s1.add_argument("--threads", type=int, default=THREADS)
    s1.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    s1.add_argument("--plain-validation", action="store_true", help="the second iteration: rounds chosen on the plain queries only")
    sub.add_parser("fit")
    sub.add_parser("read")
    sub.add_parser("fit2")
    sub.add_parser("read2")
    rg = sub.add_parser("register")
    rg.add_argument("--iteration", type=int, choices=(1, 2), default=2)
    pa = sub.add_parser("parity")
    pa.add_argument("--iteration", type=int, choices=(1, 2), default=1)
    sub.add_parser("columns")
    dg = sub.add_parser("diagnose")
    dg.add_argument("--models", nargs="+", required=True, help="labels of predict/rerank_model_<label>.json")
    a = ap.parse_args()
    if a.cmd == "stage1":
        stage1(a.label, a.plain, a.threads, a.max_rounds, a.plain_validation)
    elif a.cmd == "fit":
        fit()
    elif a.cmd == "read":
        read()
    elif a.cmd == "fit2":
        fit2()
    elif a.cmd == "read2":
        read2()
    elif a.cmd == "diagnose":
        diagnose(a.models)
    elif a.cmd == "parity":
        parity(a.iteration)
    elif a.cmd == "columns":
        columns()
    else:
        print(register(a.iteration))


if __name__ == "__main__":
    main()
