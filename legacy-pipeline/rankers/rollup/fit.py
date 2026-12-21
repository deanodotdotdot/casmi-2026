"""rollup: the champion's recipe (kernel v20: tier 2 plus the 609 GLACIER-clean would-be A and B dev molecules, the
regrouped lists at 0.2 of the class-2 weight, 720 rounds, 8 threads) with everything that read a positive dev board delta
rolled in (the user's instruction of 6 November 2026, "roll everything with a positive dev board delta up into a
submission"): glacier2's 17 columns (+0.0040 on S1), isdb's 7 (+0.0021 on P), adductfit's 23 (+0.0013 on the champion's
refit), monotone constraints on the columns whose direction tier 2 supports (+0.004) and a five-seed bag (+0.002).
The b75 ranker is left out: its one reading stacked with the champion's recipe (results/rankers/stack3) was negative.

  python -I rankers/rollup/fit.py prep              # gap-final's frames joined with the new columns -> build/rollup/frames, the dev blocks
  python -I rankers/rollup/fit.py signs             # the monotone constraints, checked on tier 2 as gap2-monotone did -> results/rollup/constraints.json
  python -I rankers/rollup/fit.py fold K            # cross-fit fold K (gap-crossfit2's folds, seed 0), read against the quick screen's base
  python -I rankers/rollup/fit.py report            # the cross-fit minus gap-crossfit2 on the same molecules -> results/rollup/crossfit.json
  python -I rankers/rollup/fit.py fit --seed S      # the final fit on tier 2 plus all 609, seed S -> build/rollup/final/seedS
  python -I rankers/rollup/fit.py bag               # the seeds averaged -> predict/rerank_model_<LABEL>.json, results/rollup/fit.json

The frames are gap-final's (rankers/gap_final/fit.py prep, byte-equal to gap-crossfit's committed record), read from
that worktree's build; the new columns come from the scorers' tables on this machine (build/rankers/{glacier2,isdb}) and
from en-adduct's blocks (its worktree's build; the full-table values, as the recipe's own refit takes frag2's). The model
has no dev reading of its own; the cross-fit is its estimate. Inputs are read from MASS_SPEC_INPUT_ROOT; outputs go to
build/rollup, results/rollup and the model file only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers import quickscreen as Q  # noqa: E402
from rankers.gap_crossfit import crossfit as C  # noqa: E402
from rankers.gap_crossfit2 import crossfit2 as X  # noqa: E402
from rankers.gap2_monotone import monotone as M  # noqa: E402

LABEL = "combined3_regroup_top300_poolstruct_t1_rollup"
MODEL = ROOT / "predict" / f"rerank_model_{LABEL}.json"
OUT = ROOT / "build/rollup"
RESULTS = ROOT / "results/rollup"
FRAMES_SRC = Q.INPUT.parent / "mass-spec-gap-final/build/gap_final"            # gap-final's frames and folds (read only)
ADDUCT_BLOCKS = Q.INPUT.parent / "mass-spec-en-adduct/build/rankers/adductfit/blocks"  # en-adduct's blocks (read only)
SECOND_BUILD = Q.INPUT.parent / "mass-spec-gap-crossfit2/build/gap_crossfit2"  # gap-crossfit2's fold reads (read only)
FIRST = ROOT / "results/gap/crossfit"
NEW_SCORERS = ("glacier2", "isdb", "adductfit")
ROUNDS, THREADS, SHARE, FOLDS, SEEDS = 720, 8, 0.2, 5, (0, 1, 2, 3, 4)
TABLE = {"t2_plain": "t2_top300", "t2_regrouped": "t2_retier_resample_top300", "t1_plain": "t1_top300", "t1_regrouped": "t1_retier_resample_top300"}
ADDUCT_BLOCK = {"t2_plain": "t2_ordinary", "t2_regrouped": "t2_resampled", "t1_plain": "t1_ordinary", "t1_regrouped": "t1_resampled",
                "ordinary": "t1_ordinary", "kept": "t1_kept", "resampled": "t1_resampled"}
# the columns whose direction is known, beyond gap2-monotone's list (checked on tier 2 before they constrain anything)
INCREASING = M.INCREASING + ("glacier2_cos", "glacier2_cos_max", "glacier2_cos_z", "glacier2_na_cos", "glacier2_k_cos", "glacier2_neg_cos",
                             "glacier2_all_cos", "glacier2_all_z", "isdb_cos", "isdb_cos_max", "isdb_cos_z",
                             "adductfit_cap_min", "adductfit_cap_mean", "adductfit_llr", "adductfit_llr_spec",
                             "adductfit_cap_min_z", "adductfit_cap_mean_z", "adductfit_llr_z")
DECREASING = M.DECREASING + ("isdb_cos_frank",)
C.OUT = OUT
X.OUT = OUT


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def commit() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def new_columns() -> dict[str, list[str]]:
    from predict.scorers import load
    return {s: list(load(s).columns) for s in NEW_SCORERS}


def features_of() -> list[str]:
    return json.loads((OUT / "features.json").read_text())["features"]


def keyed(df: pd.DataFrame) -> pd.DataFrame:
    for c in Q.KEY:
        df[c] = df[c].astype(str)
    return df


def source(scorer: str, name: str) -> Path:
    """Where frame or variant `name`'s rows of `scorer`'s columns are: the score table, or en-adduct's block."""
    if scorer == "adductfit":
        return ADDUCT_BLOCKS / f"features_{ADDUCT_BLOCK[name]}.parquet"
    table = TABLE.get(name) or Q.SUFFIX[name]
    return Q.INPUT / f"build/rankers/{scorer}/scores_{table}.parquet"


def join_new(frame: pd.DataFrame, name: str, cols: dict[str, list[str]]) -> tuple[pd.DataFrame, dict]:
    """`frame` with every new scorer's columns left-joined on the key; every row must have a row in the source (NaN
    values are allowed, infinities are not)."""
    rec = {}
    frame = keyed(frame)
    for s, columns in cols.items():
        path = source(s, name)
        t = keyed(pd.read_parquet(path, columns=Q.KEY + columns))
        clash = set(columns) & set(frame.columns)
        if clash:
            raise SystemExit(f"{name}: {s}'s columns already present: {sorted(clash)}")
        frame = frame.merge(t, on=Q.KEY, how="left", validate="one_to_one", indicator=True, sort=False)
        missing = int((frame["_merge"] != "both").sum())
        if missing:
            raise SystemExit(f"{name}: {missing} of {len(frame)} rows have no row in {path}")
        frame = frame.drop(columns="_merge")
        v = frame[columns].to_numpy(np.float64)
        if np.isinf(v).any():
            raise SystemExit(f"{name}: infinite values in {s}'s columns")
        rec[s] = {"source": str(path), "source_sha256": sha256(path), "rows_in_source": int(len(t)),
                  "nan_share": {c: round(float(np.isnan(v[:, i]).mean()), 4) for i, c in enumerate(columns)}}
    return frame, rec


def prep(a) -> None:
    from labtools.artifacts import atomic_json
    t0 = time.time()
    (OUT / "frames").mkdir(parents=True, exist_ok=False)
    mine, first = json.loads((FRAMES_SRC / "folds.json").read_text()), json.loads((FIRST / "folds.json").read_text())
    same = {key: mine[key] == first[key] for key in ("fold", "rows", "molecules", "strata_per_fold", "checks")}
    if not all(same.values()):
        raise SystemExit(f"gap-final's frames differ from gap-crossfit's committed record: {same}")
    (OUT / "folds.json").write_text(json.dumps(mine, indent=1) + "\n")
    for k in range(FOLDS):
        (OUT / f"fold{k}_ids.txt").write_text((FRAMES_SRC / f"fold{k}_ids.txt").read_text())
    meta, base_features = C.champion()
    cols = new_columns()
    features = base_features + [c for s in NEW_SCORERS for c in cols[s]]
    if len(set(features)) != len(features):
        raise SystemExit("duplicate feature names")
    rec = {"what": "rollup prep (rankers/rollup/fit.py prep): gap-final's frames joined with the new scorers' columns",
           "frames_source": str(FRAMES_SRC), "frames_source_sha256": {n: sha256(FRAMES_SRC / "frames" / f"{n}.parquet") for n in C.FRAMES},
           "folds_equal_gap_crossfit": same, "base_features": len(base_features), "new_columns": {s: cols[s] for s in NEW_SCORERS},
           "features": len(features), "frames": {}, "blocks": {}}
    for name in C.FRAMES:
        f = pd.read_parquet(FRAMES_SRC / "frames" / f"{name}.parquet")
        f, joined = join_new(f, name, cols)
        f = f[Q.KEY + ["position", "is_answer"] + features]
        f.to_parquet(OUT / "frames" / f"{name}.parquet", index=False)
        rec["frames"][name] = {"rows": int(len(f)), "molecules": int(f.molecule_id.nunique()), "joined": joined}
        Q.log(f"{name}: {len(f):,} rows, {f.molecule_id.nunique()} molecules, {len(features)} features")
    # the dev blocks the reader joins to the suite's tables: the new columns over the class1 and class2 rows of the
    # GLACIER-clean dev molecules, one file per variant (rankers/quickscreen.py read's --t1 form)
    from labtools.evaluate import ids_file
    keep = ids_file(Q.INPUT / Q.KEEP_IDS)
    (OUT / "blocks").mkdir(exist_ok=True)
    for v in Q.VARIANTS:
        df = pd.read_parquet(Q.INPUT / f"build/merge/rerank_{Q.SUFFIX[v]}.parquet", columns=Q.KEY)
        df = keyed(df)
        df = df[df.molecule_id.isin(keep) & df.condition.isin(["class1", "class2"])].reset_index(drop=True)
        df, joined = join_new(df, v, cols)
        path = OUT / "blocks" / f"{v}.parquet"
        df.to_parquet(path, index=False)
        rec["blocks"][v] = {"path": str(path), "rows": int(len(df)), "molecules": int(df.molecule_id.nunique()), "joined": joined}
        Q.log(f"block {v}: {len(df):,} rows of {df.molecule_id.nunique()} dev molecules")
    atomic_json(OUT / "features.json", {"features": features, "base_features": base_features, "new": {s: cols[s] for s in NEW_SCORERS}})
    rec["seconds"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    atomic_json(RESULTS / "prep.json", rec)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("frames", "blocks")}, indent=1), flush=True)


def frames() -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(OUT / "frames" / f"{name}.parquet") for name in C.FRAMES}


def signs(a) -> None:
    """gap2-monotone's check on the tier-2 training rows, for the rolled-up column list."""
    from labtools.artifacts import atomic_json
    target = RESULTS / "constraints.json"
    if target.exists():
        raise SystemExit(f"{target} exists: completed evidence is not overwritten")
    t0 = time.time()
    features = features_of()
    f = frames()
    frame, rframe = f["t2_plain"], f["t2_regrouped"]
    listed = {}
    for c in features:
        if c in INCREASING or c.endswith("_gap"):
            listed[c] = 1
        elif c in DECREASING or c.endswith("_rank"):
            listed[c] = -1
    tables = {"class2": frame[frame.condition == "class2"].reset_index(drop=True), "regrouped": rframe}
    if set(rframe.condition) != {"class2"}:
        raise SystemExit("the regrouped lists are class2 only")
    columns = {}
    for c, sign in listed.items():
        per = pd.concat([M.answer_percentiles(t, c) for t in tables.values()])
        by = per.groupby(level=0).agg(["sum", "size"])
        s, k = by["sum"].to_numpy(np.float64), by["size"].to_numpy(np.float64)
        if not len(s):
            columns[c] = {"listed": sign, "percentile": None, "ci95": None, "lists": 0, "molecules": 0, "kept": False}
            Q.log(f"{c:26s} {sign:+d}  no list where the answer has a value  DROPPED")
            continue
        idx = np.random.default_rng(M.SEED).integers(0, len(s), size=(M.BOOT, len(s)))
        boot = s[idx].sum(axis=1) / k[idx].sum(axis=1)
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        mean = float(s.sum() / k.sum())
        kept = bool(mean > 0.5 and lo > 0.5) if sign > 0 else bool(mean < 0.5 and hi < 0.5)
        columns[c] = {"listed": sign, "percentile": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "lists": int(k.sum()),
                      "molecules": int(len(s)), "kept": kept}
        Q.log(f"{c:26s} {sign:+d}  {mean:.4f} [{lo:.4f}, {hi:.4f}]  lists {int(k.sum())}  {'kept' if kept else 'DROPPED'}")
    final = [columns[c]["listed"] if c in columns and columns[c]["kept"] else 0 for c in features]
    prior = json.loads((ROOT / "results/gap2/monotone/constraints.json").read_text())
    agree = {c: (columns[c]["kept"] == prior["columns"][c]["kept"]) for c in prior["columns"] if c in columns}
    doc = {"what": "rollup signs (rankers/rollup/fit.py signs): gap2-monotone's check on the tier-2 training rows for the rolled-up columns",
           "definition": prior["definition"], "features": features, "columns": columns, "listed": len(listed),
           "kept": int(sum(v["kept"] for v in columns.values())),
           "kept_increasing": [c for c, v in columns.items() if v["kept"] and v["listed"] > 0],
           "kept_decreasing": [c for c, v in columns.items() if v["kept"] and v["listed"] < 0],
           "dropped": [c for c, v in columns.items() if not v["kept"]], "free_unlisted": [c for c in features if c not in listed],
           "agrees_with_gap2_monotone_on_its_columns": all(agree.values()), "disagreements": [c for c, ok in agree.items() if not ok],
           "monotone_constraints": "(" + ",".join(str(v) for v in final) + ")", "seconds": round(time.time() - t0, 1)}
    atomic_json(target, doc)
    Q.log(f"{doc['listed']} listed, {doc['kept']} kept; dropped {doc['dropped']}; disagreements with gap2-monotone {doc['disagreements']}")


def augmented(train: set, features: list[str]) -> X.Reweighted:
    from labtools.stages.stack_fit import FrameTier
    f = frames()
    frame = pd.concat([f["t2_plain"], f["t1_plain"][f["t1_plain"].molecule_id.isin(train)]], ignore_index=True)
    rframe = pd.concat([f["t2_regrouped"], f["t1_regrouped"][f["t1_regrouped"].molecule_id.isin(train)]], ignore_index=True)
    for x in (frame, rframe):
        if np.isinf(x[features].to_numpy(np.float64)).any():
            raise SystemExit("infinite training feature values")
    return X.Reweighted(FrameTier(frame, set(frame.molecule_id), features), FrameTier(rframe, set(rframe.molecule_id), features), SHARE)


def train(aug: X.Reweighted, features: list[str], seed: int):
    """gap-final's fit (the same parameters, weights and xgb.train call) with the monotone constraints and the seed."""
    import xgboost as xgb
    import benchmark.merge_rerank as mr
    from labtools.stages.stack_fit import legacy_settings
    meta, _ = C.champion()
    constraints = json.loads((RESULTS / "constraints.json").read_text())
    if constraints["features"] != features:
        raise SystemExit("constraints.json was written for other columns")
    with legacy_settings(meta["max_rounds"], THREADS):
        tr = aug.trained
        params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED, **meta["setting"],
                  "monotone_constraints": constraints["monotone_constraints"]}
        params["seed"] = seed
        if params["nthread"] != THREADS:
            raise SystemExit(f"threads {params['nthread']}")
        weights = aug.weights(2.0)
        d, _ = mr.dmatrix(aug.matrix(features)[tr], aug.y[tr].astype(int), weights[tr], aug.group[tr], "rank:ndcg", features)
        fitted = mr.Fitted(xgb.train(params, d, ROUNDS), features)
    return fitted, weights, params


def model_meta(features: list[str], params: dict, seed: int, trained_on: str) -> dict:
    meta, _ = C.champion()
    return {"scorers": list(Q.SCORERS) + list(NEW_SCORERS), "setting": meta["setting"], "rounds": ROUNDS, "rounds_fixed": True, "threads": THREADS,
            "seed": seed, "objective": "rank:ndcg", "weighting": "2:1", "variant": "A", "keep_ids": meta["keep_ids"], "git_commit": commit(),
            "monotone_constraints": params["monotone_constraints"], "trained_on": trained_on,
            "dev_reading": "none of its own: the training rows hold the dev molecules; results/rollup/crossfit.json is the estimate",
            "retier_train": "resample", "retier_weight_share": SHARE, "regrouped_query_weight": dict(X.LAST)["regrouped_query_weight"],
            "top": meta["top"], "max_rounds": meta["max_rounds"], "plain_validation": meta["plain_validation"], "features_n": len(features)}


def export(fitted, aug, features: list[str], params: dict, seed: int, trained_on: str) -> dict:
    """predict.rerank.export_xgb's document, with an infinite split threshold (XGBoost's "missing against every value"
    split, which the sparse isdb columns invite) clipped to the float32 range: `x < -inf` and `x < -3.4e38` route every
    finite value the same way, and the features hold no infinities (prep checks), so the trees are unchanged; the
    check against the booster's own margins below says so on the training rows."""
    from predict.rerank import TreeModel, export_xgb
    model = export_xgb(fitted.model, features, model_meta(features, params, seed, trained_on))
    big = float(np.finfo(np.float32).max)
    clipped = 0
    for t in model["trees"]:
        thr = np.asarray(t["threshold"], np.float64)
        bad = ~np.isfinite(thr)
        if bad.any():
            clipped += int(bad.sum())
            t["threshold"] = [float(v) for v in np.clip(thr, -big, big)]
        if not np.all(np.isfinite(np.asarray(t["value"], np.float64))):
            raise SystemExit("an infinite leaf value")
    model["meta"]["infinite_thresholds_clipped_to_float32_range"] = clipped
    matrix = aug.matrix(features)
    if not np.allclose(TreeModel(model).raw(matrix), fitted.raw(matrix), atol=1e-5, rtol=0):
        raise SystemExit("exported model differs from the fitted booster")
    return model


def gain_share(fitted) -> dict:
    gain = fitted.model.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    return {c: round(gain[c] / total, 5) for c in sorted(gain, key=gain.get, reverse=True)}


def fold(a) -> None:
    from labtools.artifacts import atomic_json
    from labtools.evaluate import evaluate, ids_file
    t0 = time.time()
    k, seed = a.k, a.seed
    out = OUT / f"fold{k}"
    out.mkdir(parents=True, exist_ok=False)
    features = features_of()
    folds = json.loads((OUT / "folds.json").read_text())["fold"]
    train_ids = {m for m, f in folds.items() if f != k}
    read_ids = ids_file(OUT / f"fold{k}_ids.txt")
    if train_ids & read_ids or not {m for m, f in folds.items() if f == k} <= read_ids:
        raise SystemExit("the fold's reading molecules overlap its training molecules")
    aug = augmented(train_ids, features)
    if (set(aug.plain.frame.molecule_id) | set(aug.retier.frame.molecule_id)) & read_ids:
        raise SystemExit("a molecule this fold reads has a row in its training frame")
    Q.log(f"fold {k}: {aug.plain.n} plain rows of {len(aug.plain.ids)} molecules, {aug.retier.n} regrouped rows of {len(aug.retier.ids)}; "
          f"{len(features)} features, {ROUNDS} rounds, {THREADS} threads, seed {seed}")
    fitted, weights, params = train(aug, features, seed)
    model = export(fitted, aug, features, params, seed, f"tier 2 plus the tier-1 dev would-be A and B molecules outside fold {k} (rankers/rollup/fit.py fold)")
    atomic_json(out / "model.json", model)
    atomic_json(out / "weight.json", dict(X.LAST))
    record = {"what": "rollup cross-fit fold (rankers/rollup/fit.py fold)", "fold": k, "seed": seed, "rounds": ROUNDS, "threads": THREADS,
              "features": len(features), "monotone_constraints": params["monotone_constraints"],
              "rows": {"plain": int(aug.plain.n), "regrouped": int(aug.retier.n)},
              "molecules": {"plain": int(len(aug.plain.ids)), "regrouped": int(len(aug.retier.ids))}, "weight": dict(X.LAST),
              "molecules_read": len(read_ids), "gain_share": dict(list(gain_share(fitted).items())[:40]), "fit_seconds": round(time.time() - t0, 1)}
    atomic_json(out / "fit.json", record)
    Q.log(f"fold {k}: fitted in {record['fit_seconds']} s")
    del aug, fitted
    keep = ids_file(Q.INPUT / Q.KEEP_IDS)
    blocks = {v: OUT / "blocks" / f"{v}.parquet" for v in Q.VARIANTS}
    tables = Q.joined_tables(out, blocks, keep, "tables")
    base_tables = {v: Q.BASE / "tables" / f"{v}.parquet" for v in Q.VARIANTS}
    candidate = Q.spec(f"rollup-fold{k}", out / "model.json", tables)
    candidate["keep_ids"] = str(OUT / f"fold{k}_ids.txt")
    suite = json.loads((ROOT / "suites/dev-v2-top300.json").read_text())
    result = evaluate(candidate, Q.spec("quickscreen-base", Q.BASE / "model.json", base_tables), suite, out / "evaluation", input_root=Q.INPUT)
    if set(result["selection"]["molecule_ids"]) != read_ids:
        raise SystemExit("the evaluator read other molecules than the fold's")
    Q.log(f"fold {k}: read {len(read_ids)} molecules; done in {round(time.time() - t0, 1)} s")


def per_molecule(base: Path, g: str) -> pd.DataFrame:
    pm = pd.concat([pd.DataFrame(json.loads((base / f"fold{k}/evaluation/result.json").read_text())["per_molecule"][g]) for k in range(FOLDS)],
                   ignore_index=True)
    pm["molecule_id"] = pm.molecule_id.astype(str)
    return pm.sort_values("molecule_id").reset_index(drop=True)


def report(a) -> None:
    from labtools.artifacts import atomic_json, file_hash
    from rankers import realistic as R
    RESULTS.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "crossfit.json").exists():
        raise SystemExit("results/rollup/crossfit.json exists: completed evidence is not overwritten")
    refs = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    name_of = {"class1_refs": R.CLASS1, "class2_A": R.CLASS2A, "regrouped_kept": R.REGROUPED, "regrouped_resampled": R.REGROUPED_RESAMPLED}

    def row(d: np.ndarray, mine=None, theirs=None) -> dict:
        r = {"n": int(len(d)), "delta": round(float(d.mean()), 4), "ci95": Q.boot_mean([(d, 1.0)]), "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
        if mine is not None:
            r["rollup_mrr"], r["other_mrr"] = round(float(mine.mean()), 4), round(float(theirs.mean()), 4)
        return r

    doc = {"what": "rollup cross-fit (rankers/rollup/fit.py report): the rolled-up recipe cross-fitted on gap-crossfit2's folds, minus "
                   "gap-crossfit2 (the champion's recipe, the same folds and base arm) and minus the quick screen's base, paired over the same molecules",
           "folds": FOLDS, "seed": 0, "features": len(features_of()), "constraints": json.loads((RESULTS / "constraints.json").read_text())["kept"],
           "fits": {str(k): json.loads((OUT / f"fold{k}/fit.json").read_text()) for k in range(FOLDS)},
           "versus_crossfit2": {"groups": {}, "test_like": {}}, "versus_base": {"groups": {}, "test_like": {}},
           "crossfit2_source": {str(k): file_hash(SECOND_BUILD / f"fold{k}/evaluation/result.json") for k in range(FOLDS)},
           "bootstrap": {"note": "paired, over molecules (rankers.quickscreen.boot_mean; the board deltas rankers.realistic.board_reading)",
                         "resamples": Q.BOOT, "seed": Q.SEED}}
    base_diff = 0.0
    for which, other in (("versus_crossfit2", "candidate_rr"), ("versus_base", "baseline_rr")):
        parts, zero_d = {}, {}
        for g in Q.GROUPS:
            mine = per_molecule(OUT, g)
            theirs = per_molecule(SECOND_BUILD, g) if which == "versus_crossfit2" else mine
            if not (mine.molecule_id == theirs.molecule_id).all():
                raise SystemExit(f"{g}: the two cross-fits read other molecules")
            if which == "versus_crossfit2":
                base_diff = max(base_diff, float((mine.baseline_rr - theirs.baseline_rr).abs().max()))
            d = (mine.candidate_rr - theirs[other]).to_numpy(np.float64)
            doc[which]["groups"][g] = row(d, mine.candidate_rr.to_numpy(), theirs[other].to_numpy())
            if g in name_of:
                parts[name_of[g]] = (mine.molecule_id.to_numpy(), d)
            if g != "class1_refs":
                zero = np.array([refs.get(m) == "0" for m in mine.molecule_id])
                zero_d[g] = d[zero]
                doc[which]["test_like"][g + "_refs0"] = row(d[zero])
            else:
                zero_d[g] = d
        regrouped0 = (zero_d["regrouped_kept"] + zero_d["regrouped_resampled"]) / 2.0
        doc[which]["expected_board"] = {t: R.board_reading(parts, regrouped=t) for t in ("kept", "resampled", "mean")}
        doc[which]["test_like"]["board"] = {
            "definition": "0.19 x class1_refs + 0.28 x class2_A (refs 0) + 0.16 x mean of the two regrouped tables (refs 0)",
            "delta": round(Q.P1 * float(zero_d["class1_refs"].mean()) + Q.P2A * float(zero_d["class2_A"].mean()) + Q.P2B * float(regrouped0.mean()), 4),
            "ci95": Q.boot_mean([(zero_d["class1_refs"], Q.P1), (zero_d["class2_A"], Q.P2A), (regrouped0, Q.P2B)])}
    doc["base_arm_largest_rr_difference_between_the_two_cross_fits"] = base_diff
    atomic_json(RESULTS / "crossfit.json", doc)

    def cell(v: dict) -> str:
        return f"{v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"

    lines = ["| group | n | rollup | crossfit2 | rollup minus crossfit2 [95 %] | better / worse | rollup minus base |", "|---|---|---|---|---|---|---|"]
    for g in Q.GROUPS:
        v, b = doc["versus_crossfit2"]["groups"][g], doc["versus_base"]["groups"][g]
        lines.append(f"| {g} | {v['n']} | {v['rollup_mrr']:.4f} | {v['other_mrr']:.4f} | {cell(v)} | {v['better']} / {v['worse']} | {cell(b)} |")
    for g in [k for k in doc["versus_crossfit2"]["test_like"] if k != "board"]:
        v, b = doc["versus_crossfit2"]["test_like"][g], doc["versus_base"]["test_like"][g]
        lines.append(f"| {g} | {v['n']} | | | {cell(v)} | {v['better']} / {v['worse']} | {cell(b)} |")
    lines += ["", "| reading | rollup minus crossfit2 | rollup minus base |", "|---|---|---|"]
    for p in doc["versus_crossfit2"]["expected_board"]["mean"]:
        lines.append(f"| expected board delta, p2B {p} (regrouped term: mean of the two tables) | {cell(doc['versus_crossfit2']['expected_board']['mean'][p])} "
                     f"| {cell(doc['versus_base']['expected_board']['mean'][p])} |")
    lines.append(f"| test-like board delta | {cell(doc['versus_crossfit2']['test_like']['board'])} | {cell(doc['versus_base']['test_like']['board'])} |")
    (RESULTS / "screen.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def fit(a) -> None:
    from labtools.artifacts import atomic_json
    t0 = time.time()
    seed = a.seed
    out = OUT / "final" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=False)
    features = features_of()
    molecules = set(json.loads((OUT / "folds.json").read_text())["fold"])
    if len(molecules) != 609:
        raise SystemExit(f"{len(molecules)} dev molecules, not 609")
    from rankers import realistic as R
    if not R.dev_mask(np.array(sorted(molecules))).all():
        raise SystemExit("a final-slice molecule among the training molecules")
    aug = augmented(molecules, features)
    fitted, weights, params = train(aug, features, seed)
    model = export(fitted, aug, features, params, seed,
                   "tier 2 plus the 609 GLACIER-clean would-be A and B tier-1 dev molecules (rankers/rollup/fit.py fit; gap-final's recipe)")
    atomic_json(out / "model.json", model)
    record = {"what": "rollup final fit (rankers/rollup/fit.py fit)", "seed": seed, "rounds": ROUNDS, "threads": THREADS, "features": len(features),
              "n_trees": model["n_trees"], "monotone_constraints": params["monotone_constraints"], "parameters": {k: v for k, v in params.items()},
              "rows": {"plain": int(aug.plain.n), "regrouped": int(aug.retier.n)},
              "molecules": {"plain": int(len(aug.plain.ids)), "regrouped": int(len(aug.retier.ids))}, "weight": dict(X.LAST),
              "query_weight_values": sorted({round(float(w), 6) for w in weights}), "gain_share": gain_share(fitted),
              "git_commit": commit(), "seconds": round(time.time() - t0, 1)}
    atomic_json(out / "fit.json", record)
    Q.log(f"seed {seed}: {model['n_trees']} trees in {record['seconds']} s -> {out / 'model.json'}")


def bag(a) -> None:
    from labtools.artifacts import atomic_json
    from predict.rerank import TreeModel
    if MODEL.exists():
        raise SystemExit(f"{MODEL} exists: completed evidence is not overwritten")
    dirs = [OUT / "final" / f"seed{s}" for s in SEEDS]
    models = [json.loads((d / "model.json").read_text()) for d in dirs]
    fits = [json.loads((d / "fit.json").read_text()) for d in dirs]
    n = len(models)
    if any(m["features"] != models[0]["features"] or m["objective"] != models[0]["objective"] for m in models):
        raise SystemExit("the seeds' models differ in features or objective")
    trees = [{**t, "value": [v / n for v in t["value"]]} for m in models for t in m["trees"]]
    doc = {**models[0], "trees": trees, "n_trees": len(trees),
           "base_score": float(np.mean([m["base_score"] for m in models])), "base_margin": float(np.mean([m["base_margin"] for m in models])),
           "meta": {**models[0]["meta"], "seed": None, "bag": {"seeds": list(SEEDS), "members_sha256": [sha256(d / "model.json") for d in dirs]}}}
    rng = np.random.default_rng(0)
    Xr = rng.normal(size=(200, len(doc["features"])))
    if not np.allclose(TreeModel(doc).raw(Xr), np.mean([TreeModel(m).raw(Xr) for m in models], axis=0), atol=1e-5, rtol=0):
        raise SystemExit("the bagged model is not the mean of its members")
    MODEL.write_text(json.dumps(doc) + "\n")
    gains = {}
    for f in fits:
        for c, v in f["gain_share"].items():
            gains[c] = gains.get(c, 0.0) + v / n
    record = {"what": "rollup bag (rankers/rollup/fit.py bag): the five seeds' fits averaged, each leaf divided by five",
              "model": str(MODEL.relative_to(ROOT)), "model_sha256": sha256(MODEL), "model_md5": hashlib.md5(MODEL.read_bytes()).hexdigest(),
              "features": len(doc["features"]), "n_trees": doc["n_trees"], "seeds": list(SEEDS), "members": [str(d) for d in dirs],
              "member_fits": fits, "gain_share_mean": {c: round(v, 5) for c, v in sorted(gains.items(), key=lambda x: -x[1])[:40]},
              "git_commit": commit()}
    atomic_json(RESULTS / "fit.json", record)
    Q.log(f"{n} models, {doc['n_trees']} trees -> {MODEL} (sha256 {record['model_sha256'][:12]})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("prep")
    sub.add_parser("signs")
    f = sub.add_parser("fold")
    f.add_argument("k", type=int, choices=range(FOLDS))
    f.add_argument("--seed", type=int, default=0)
    sub.add_parser("report")
    ft = sub.add_parser("fit")
    ft.add_argument("--seed", type=int, required=True)
    sub.add_parser("bag")
    a = ap.parse_args()
    {"prep": prep, "signs": signs, "fold": fold, "report": report, "fit": fit, "bag": bag}[a.command](a)


if __name__ == "__main__":
    main()
