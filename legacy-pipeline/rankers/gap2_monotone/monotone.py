"""gap2-monotone: the champion's trees refitted with monotone constraints on the columns whose direction is known
(the second gap round, 6 November 2026; the brief's design, fixed before any dev number).

  python -I rankers/gap2_monotone/monotone.py signs         # the constraint list, checked on tier 2 only
  python -I rankers/gap2_monotone/monotone.py fit --free    # no constraints: must give the base arm's 720 trees exactly
  python -I rankers/gap2_monotone/monotone.py fit           # the constrained fit -> build/gap2_monotone/constrained
  python -I rankers/quickscreen.py read --out build/gap2_monotone/constrained
  python -I rankers/gap2_monotone/monotone.py record        # results/gap2/monotone/monotone.json

signs. The manager's list (INCREASING, DECREASING, every `_gap` column +1, every `_rank` column -1) is checked on the
tier-2 training rows: per column, the mean over lists (each molecule's class-2 list and its regrouped list) of the
answer's within-list percentile, (rows below + half the other ties) / (rows with a value - 1); rows without a value
are left out, and so is a list whose answer has no value or that has one valued row. A constraint is kept only where
that mean is on the constrained side of 0.5 and its molecule-bootstrap interval (2,000 resamples, seed 0) excludes
0.5; otherwise the column stays in the model, free. No sign is flipped.

fit. rankers/quickscreen.py fit's code path with no blocks and no drops (the same frames, Augmented rows, weights,
parameters and xgb.train call at 720 rounds, 8 threads, seed 0), plus `monotone_constraints` in the model's column
order unless --free. It also reads the recipe's inner-validation curve (benchmark.merge_rerank.fit's split, 800
rounds) for the same parameters. Inputs are read from MASS_SPEC_INPUT_ROOT; outputs go to build/gap2_monotone and
results/gap2/monotone only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers import quickscreen as Q  # noqa: E402

OUT = ROOT / "build/gap2_monotone"
RESULTS = ROOT / "results/gap2/monotone"
ROUNDS, THREADS, SEED, BOOT = 720, 8, 0, 2000
INCREASING = ("ranker_score", "ranker_z", "ranker_max", "ranker_min", "ranker_wmean", "order_score", "pop", "pop_pmid",
              "pop_patent", "n_taxa", "lib_best_cosine", "lib_mean_cosine", "lib_matching_share", "frag_explained_mean",
              "frag_explained_max", "frag2_explained", "frag2_weighted", "frag2_cover", "frag2_cover_w", "frag2_precision",
              "frag2_llr", "glacier_cos", "glacier_cos_max", "glacier_cos_z", "analogue_ap", "analogue_a1", "analogue_ap_ent",
              "analogue_tan_max", "analogue_tan_top", "analogue_tan_wmean")
DECREASING = ("s4_rank", "lib_rank", "mass_error_ppm")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manager_list(features: list[str]) -> dict[str, int]:
    """The brief's list in the model's column order: +1 increasing, -1 decreasing; every other column is free."""
    missing = [c for c in INCREASING + DECREASING if c not in features]
    if missing:
        raise SystemExit(f"listed columns the model does not have: {missing}")
    signs = {}
    for f in features:
        if f in INCREASING or f.endswith("_gap"):
            signs[f] = 1
        elif f in DECREASING or f.endswith("_rank"):
            signs[f] = -1
    return signs


def training():
    """The quick screen's training rows with no blocks and no drops (rankers.quickscreen.fit, line for line)."""
    from labtools.stages.common import ids
    from labtools.stages.stack_fit import FrameTier, _training_frame
    from rankers import regroup
    champion = json.loads((Q.BUNDLE / "model/model.json").read_text())
    meta, features = champion["meta"], list(champion["features"])
    inputs = Q.bundle_inputs()
    allowed, forbidden = ids(inputs["train_ids"]), ids(inputs["exclude_ids"])
    frame = _training_frame(inputs, allowed, forbidden, meta["top"])
    rframe = _training_frame(inputs, allowed, forbidden, meta["top"], True)
    if not set(rframe.molecule_id) <= set(frame.molecule_id):
        raise SystemExit("regrouped molecules outside the ordinary rows")
    for f in (frame, rframe):
        if np.isinf(f[features].to_numpy(np.float64)).any():
            raise SystemExit("infinite training feature values")
    plain = FrameTier(frame, set(frame.molecule_id), features)
    retier = FrameTier(rframe, set(rframe.molecule_id), features)
    aug = regroup.Augmented(plain, retier, meta["retier_weight_share"])
    Q.log(f"{plain.n} ordinary rows of {len(plain.ids)} molecules, {retier.n} regrouped rows of {len(retier.ids)}; {len(features)} features")
    return meta, features, frame, rframe, aug


def answer_percentiles(table: pd.DataFrame, column: str) -> pd.Series:
    """Per list (molecule) of `table`: the answer's within-list percentile under `column`, ties averaged, over the rows
    with a value; the mean over the answer's rows when a list has several; no entry when it has none."""
    t = table.loc[table[column].notna(), ["molecule_id", "is_answer", column]]
    g = t.groupby("molecule_id", sort=False)[column]
    n = g.transform("size")
    pct = (g.rank(method="average") - 1.0) / (n - 1.0)
    keep = t.is_answer.to_numpy(bool) & (n.to_numpy() > 1)
    return pct[keep].groupby(t.molecule_id[keep]).mean()


def signs(a) -> None:
    from labtools.artifacts import atomic_json
    target = RESULTS / "constraints.json"
    if target.exists():
        raise SystemExit(f"{target} exists: completed evidence is not overwritten")
    t0 = time.time()
    meta, features, frame, rframe, aug = training()
    listed = manager_list(features)
    tables = {"class2": frame[frame.condition == "class2"].reset_index(drop=True), "regrouped": rframe}
    if set(rframe.condition) != {"class2"}:
        raise SystemExit("the regrouped lists are class2 only")
    answers = {k: int(t.groupby("molecule_id").is_answer.sum().gt(0).sum()) for k, t in tables.items()}
    several = {k: int(t.groupby("molecule_id").is_answer.sum().gt(1).sum()) for k, t in tables.items()}
    columns = {}
    for c, sign in listed.items():
        per = pd.concat([answer_percentiles(t, c) for t in tables.values()])
        by = per.groupby(level=0).agg(["sum", "size"])
        s, k = by["sum"].to_numpy(np.float64), by["size"].to_numpy(np.float64)
        if not len(s):  # the answer has no value under this column in any list: nothing supports the constraint
            columns[c] = {"listed": sign, "percentile": None, "ci95": None, "lists": 0, "molecules": 0, "kept": False}
            Q.log(f"{c:24s} {sign:+d}  no list where the answer has a value  DROPPED")
            continue
        idx = np.random.default_rng(SEED).integers(0, len(s), size=(BOOT, len(s)))
        boot = s[idx].sum(axis=1) / k[idx].sum(axis=1)
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        mean = float(s.sum() / k.sum())
        kept = bool(mean > 0.5 and lo > 0.5) if sign > 0 else bool(mean < 0.5 and hi < 0.5)
        columns[c] = {"listed": sign, "percentile": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "lists": int(k.sum()),
                      "molecules": int(len(s)), "kept": kept}
        Q.log(f"{c:24s} {sign:+d}  {mean:.4f} [{lo:.4f}, {hi:.4f}]  lists {int(k.sum())}  {'kept' if kept else 'DROPPED'}")
    final = [columns[f]["listed"] if f in columns and columns[f]["kept"] else 0 for f in features]
    doc = {"what": "gap2-monotone signs (rankers/gap2_monotone/monotone.py signs): the manager's list checked on the tier-2 training rows only",
           "definition": "per column: the mean over lists (each tier-2 molecule's class-2 list and its regrouped list) of the answer's "
                         "within-list percentile, (rank with ties averaged - 1) / (rows with a value - 1); a constraint is kept where the mean "
                         "is on its side of 0.5 and the molecule-bootstrap 95 % interval (2,000 resamples, seed 0) excludes 0.5",
           "rows": {"class2": int(len(tables["class2"])), "regrouped": int(len(rframe))},
           "lists": {k: int(t.molecule_id.nunique()) for k, t in tables.items()}, "lists_with_the_answer": answers,
           "lists_with_several_answer_rows": several, "features": features, "columns": columns,
           "listed": len(listed), "kept": int(sum(v["kept"] for v in columns.values())),
           "kept_increasing": [c for c, v in columns.items() if v["kept"] and v["listed"] > 0],
           "kept_decreasing": [c for c, v in columns.items() if v["kept"] and v["listed"] < 0],
           "dropped": [c for c, v in columns.items() if not v["kept"]],
           "free_unlisted": [f for f in features if f not in listed],
           "monotone_constraints": "(" + ",".join(str(v) for v in final) + ")",
           "bundle": str(Q.BUNDLE), "seconds": round(time.time() - t0, 1)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    atomic_json(target, doc)
    Q.log(f"{doc['listed']} listed, {doc['kept']} kept, dropped: {doc['dropped']} -> {target}")


def inner_curve(aug, features, params: dict, max_rounds: int) -> dict:
    """The recipe's inner-validation curve for `params` (benchmark.merge_rerank.fit's first half: the grouped 20 % split
    of the molecules at seed 0, the metric over the validation molecules' rows), without its refit."""
    import xgboost as xgb
    from sklearn.model_selection import GroupShuffleSplit
    import benchmark.merge_rerank as mr
    rows = aug.trained
    X, y, w, groups, qid = aug.matrix(features)[rows], aug.y[rows].astype(int), aug.weights(2.0)[rows], aug.mol[rows], aug.group[rows]
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=mr.INNER_VALIDATION, random_state=0).split(X, y, groups))
    dtr, _ = mr.dmatrix(X[tr], y[tr], w[tr], qid[tr], "rank:ndcg", features)
    dva, _ = mr.dmatrix(X[va], y[va], w[va], qid[va], "rank:ndcg", features)
    hist: dict = {}
    xgb.train(params, dtr, max_rounds, evals=[(dva, "val")], evals_result=hist, verbose_eval=False)
    curve = np.asarray(hist["val"][params["eval_metric"]])
    return {"metric": params["eval_metric"], "max_rounds": max_rounds, "at_rounds": {str(ROUNDS): round(float(curve[ROUNDS - 1]), 6)},
            "best_round": int(np.argmax(curve)) + 1, "best": round(float(curve.max()), 6),
            "validation_molecules": int(len(np.unique(groups[va])))}


def fit(a) -> None:
    import xgboost as xgb
    import benchmark.merge_rerank as mr
    from labtools.artifacts import atomic_json
    from labtools.stages.stack_fit import legacy_settings
    from predict.rerank import TreeModel, export_xgb
    t0 = time.time()
    out = OUT / ("free" if a.free else "constrained")
    out.mkdir(parents=True, exist_ok=False)
    meta, features, _, _, aug = training()
    setting = meta["setting"]
    constraints = None
    if not a.free:
        doc = json.loads((RESULTS / "constraints.json").read_text())
        if doc["features"] != features:
            raise SystemExit("constraints.json was written for other columns")
        constraints = doc["monotone_constraints"]
        if len(constraints.strip("()").split(",")) != len(features):
            raise SystemExit("one constraint per column is needed")
    with legacy_settings(meta["max_rounds"], THREADS):
        tr = aug.trained
        params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED, **setting}
        if constraints:
            params["monotone_constraints"] = constraints
        if params["seed"] != SEED or params["nthread"] != THREADS:
            raise SystemExit(f"seed {params['seed']}, threads {params['nthread']}")
        d, _ = mr.dmatrix(aug.matrix(features)[tr], aug.y[tr].astype(int), aug.weights(2.0)[tr], aug.group[tr], "rank:ndcg", features)
        fitted = mr.Fitted(xgb.train(params, d, ROUNDS), features)
        Q.log(f"fitted {ROUNDS} rounds ({time.time() - t0:.0f} s)")
        inner = inner_curve(aug, features, params, meta["max_rounds"])
    model = export_xgb(fitted.model, features, {
        "top": meta["top"], "table_tag": None, "rounds": ROUNDS, "setting": setting, "objective": "rank:ndcg",
        "weighting": "2:1", "variant": "A", "trained_on": "tier 2, rankers/gap2_monotone/monotone.py (the quick screen's fit" +
        (")" if a.free else " plus monotone constraints)"), "monotone_constraints": constraints,
        "retier_train": "resample", "retier_weight_share": meta["retier_weight_share"], "max_rounds": meta["max_rounds"],
        "plain_validation": meta["plain_validation"]})
    matrix = aug.matrix(features)
    if not np.allclose(TreeModel(model).raw(matrix), fitted.raw(matrix), atol=1e-5, rtol=0):
        raise SystemExit("exported model differs from the fitted booster")
    atomic_json(out / "model.json", model)
    gain = fitted.model.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    used = json.loads(fitted.model.save_config())["learner"]["gradient_booster"]["tree_train_param"]["monotone_constraints"]
    record = {"what": "gap2-monotone fit (rankers/gap2_monotone/monotone.py fit" + (" --free)" if a.free else ")"),
              "features": features, "new_columns": [], "dropped": [], "rounds": ROUNDS, "rounds_fixed": True, "threads": THREADS,
              "seed": params["seed"], "parameters": params, "monotone_constraints": constraints, "booster_monotone_constraints": used,
              "constrained_columns": 0 if a.free else int(sum(v != "0" for v in constraints.strip("()").split(","))),
              "training_molecules": len(aug.plain.ids), "regrouped_molecules": len(aug.retier.ids),
              "rows": {"ordinary": aug.plain.n, "regrouped": aug.retier.n}, "inner_validation": inner,
              "gain_share": {c: round(gain[c] / total, 5) for c in sorted(gain, key=gain.get, reverse=True)},
              "model_sha256": sha256(out / "model.json"), "bundle": str(Q.BUNDLE), "seconds": round(time.time() - t0, 1)}
    atomic_json(out / "fit.json", record)
    Q.log(f"inner validation {inner}; {record['seconds']} s -> {out / 'model.json'}")
    if a.free:
        base = json.loads((Q.BASE / "model.json").read_text())
        base_fit = json.loads((Q.BASE / "fit.json").read_text())
        same = {"features": model["features"] == base["features"], "n_trees": model["n_trees"] == base["n_trees"] == ROUNDS,
                "trees": model["trees"] == base["trees"], "base_margin": model["base_margin"] == base["base_margin"]}
        check = {"what": "gap2-monotone check: this module's fit without constraints against the shared base arm",
                 "base_model": str(Q.BASE / "model.json"), "base_model_sha256": sha256(Q.BASE / "model.json"),
                 "free_model_sha256": record["model_sha256"], "equal": same,
                 "inner_validation": {"base_recorded": base_fit["inner_metric"], "base_rounds": base_fit["rounds"], "free": inner},
                 "seconds": record["seconds"]}
        RESULTS.mkdir(parents=True, exist_ok=True)
        atomic_json(RESULTS / "check_free.json", check)
        print(json.dumps(check, indent=1), flush=True)
        if not all(same.values()):
            raise SystemExit("the fit without constraints does not reproduce the base arm")


def record(a) -> None:
    """One JSON record of every number in the README: the constraint list, the check, the two fits, the read."""
    from labtools.artifacts import atomic_json
    target = RESULTS / "monotone.json"
    if target.exists():
        raise SystemExit(f"{target} exists: completed evidence is not overwritten")
    con = json.loads((RESULTS / "constraints.json").read_text())
    check = json.loads((RESULTS / "check_free.json").read_text())
    if not all(check["equal"].values()):
        raise SystemExit("the free fit did not reproduce the base arm")
    free = json.loads((OUT / "free/fit.json").read_text())
    fitted = json.loads((OUT / "constrained/fit.json").read_text())
    screen = json.loads((OUT / "constrained/screen.json").read_text())
    if fitted["monotone_constraints"] != con["monotone_constraints"]:
        raise SystemExit("the constrained fit used another list")
    top = sorted(free["gain_share"], key=free["gain_share"].get, reverse=True)[:15]  # the stored JSON is sorted by name
    top_c = sorted(fitted["gain_share"], key=fitted["gain_share"].get, reverse=True)[:15]
    doc = {"what": "gap2-monotone: the champion's quick-screen trees with monotone constraints against the unconstrained base arm",
           "constraints": {k: con[k] for k in ("listed", "kept", "kept_increasing", "kept_decreasing", "dropped", "monotone_constraints")},
           "dropped_columns": {c: con["columns"][c] for c in con["dropped"]},
           "check_free": check,
           "fit": {k: fitted[k] for k in ("rounds", "threads", "seed", "parameters", "constrained_columns", "booster_monotone_constraints",
                                          "training_molecules", "regrouped_molecules", "rows", "inner_validation", "model_sha256", "seconds")},
           "inner_validation": {"base": free["inner_validation"], "constrained": fitted["inner_validation"]},
           "gain_share_base_top15": {c: {"base": free["gain_share"].get(c, 0.0), "constrained": fitted["gain_share"].get(c, 0.0),
                                         "constraint": con["columns"].get(c, {}).get("listed", 0) if con["columns"].get(c, {}).get("kept") else 0}
                                     for c in top},
           "gain_share_constrained_top15": {c: {"base": free["gain_share"].get(c, 0.0), "constrained": fitted["gain_share"].get(c, 0.0),
                                                "constraint": con["columns"].get(c, {}).get("listed", 0) if con["columns"].get(c, {}).get("kept") else 0}
                                            for c in top_c},
           "gain_share_constrained_columns": {"base": round(sum(v for c, v in free["gain_share"].items() if con["columns"].get(c, {}).get("kept")), 5),
                                              "constrained": round(sum(v for c, v in fitted["gain_share"].items() if con["columns"].get(c, {}).get("kept")), 5)},
           "columns_used": {"base": len(free["gain_share"]), "constrained": len(fitted["gain_share"])},
           "screen": screen,
           "noise_floor": {"source": "results/gap/bag/README.md", "group": 0.017, "refs0_subset": 0.032, "expected_board": 0.0013, "test_like_board": 0.003}}
    atomic_json(target, doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ("screen", "check_free", "fit")}, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("signs")
    f = sub.add_parser("fit")
    f.add_argument("--free", action="store_true", help="no constraints: the check against the base arm")
    sub.add_parser("record")
    a = ap.parse_args()
    {"signs": signs, "fit": fit, "record": record}[a.command](a)


if __name__ == "__main__":
    main()
