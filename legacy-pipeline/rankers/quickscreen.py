"""A quick screen of extra re-ranker columns against the champion's recipe (the gap round, 6 November 2026).

What it is. One fit and one dev read per candidate, about a quarter of an hour, for experiments that ask "do these
columns (or these training weights) add to the champion's trees?". It is a screen, not the champion's procedure:

- fit: the champion recipe's final refit only (rankers.regroup.fit_rows on the baseline bundle's tier-2 rows with the
  regrouped lists, counts resampled, at the recorded weight share; the rounds chosen on the inner validation split as
  the recipe does). The recipe's five-fold cross-validation, which only produces tier-2 out-of-fold readings, is
  skipped, so a quick fit takes about a seventh of a full refit. Fitted columns (frag2's) take their full-table
  values, as in the recipe's own refit.
- read: labtools.evaluate.evaluate (the standard dev reader: metric-key deduplication, the suite's groups, paired
  bootstrap) of the candidate's model against a base model fitted the same way, on dev-v2-top300 restricted to the
  GLACIER-clean dev molecules, plus the same paired differences on the molecules with no other reference spectrum
  (`refs == "0"`), the test-like subset, and the expected board delta (rankers.realistic.board_reading).

Both arms must come from this script with the same thread count (XGBoost's threads are numerics) and the same
rounds. A candidate therefore takes the base arm's rounds unless told otherwise: choosing them per arm on the inner
validation split moved the dev groups by up to 0.02 for a random column (363 rounds against 720:
build/quickscreen/null_random), and at the base's rounds the same random column still moves a group by up to about
0.01 and the test-like board delta by 0.003 [-0.007, +0.014] (build/quickscreen/null_random_r720). Read a screen
against that noise. A screen that passes is a reason to run the champion's full procedure
(labtools.stages.stack_fit), not a promotion.

  # the base arm (the manager ran it once; BASE below)
  python -I rankers/quickscreen.py fit --out build/quickscreen/base --select-rounds

  # a candidate: extra column blocks keyed by condition, molecule_id, candidate_key
  python -I rankers/quickscreen.py fit --out build/quickscreen/mine \
      --t2 ordinary=blocks/t2_ordinary.parquet resampled=blocks/t2_resampled.parquet
  python -I rankers/quickscreen.py read --out build/quickscreen/mine \
      --t1 ordinary=blocks/t1_ordinary.parquet kept=blocks/t1_kept.parquet resampled=blocks/t1_resampled.parquet

A block is a parquet file with the three key columns and one float column per new feature (NaN where a value does not
exist, never infinity). Tier-2 blocks must cover every training row of their table (the bundle's
candidates_t2_{ordinary,resampled}); tier-1 blocks every class1 and class2 row of the GLACIER-clean dev molecules in
the suite's three tables (build/merge/rerank_t1_top300.parquet, rerank_t1_retier_top300.parquet,
rerank_t1_retier_resample_top300.parquet). Extra rows are ignored. In the "resampled" tables the retiered answer
carries a donor's documentation counts; a new documentation column must follow the same rule there or say that it
does not. `--drop` removes base columns from the candidate (an ablation); `--molecule-weights` multiplies the
training queries' weights per molecule; `--train-ids` restricts the training molecules; `--rounds N` fixes the rounds
(default: the base arm's), `--select-rounds` chooses them on the inner validation split as the recipe does (the base
arm was fitted that way).
`--seed` changes XGBoost's seed (the base arm's is 0). `bag --out DIR --models DIR...` writes the average of several
fits as one model (their trees concatenated, each leaf divided by the number of models), read like any other fit.
`read --keep-ids FILE --tag NAME` reads over another set of dev molecules (the final slice is always excluded by the
suite) and writes screen_NAME.*; the default set is the GLACIER-clean dev molecules, the only ones on which arms with
GLACIER's columns can be read, so use another set only for arms fitted with `--drop` of every glacier_* column, and
give `--base` a base arm fitted the same way. Every read also reports the groups per slice (gnps, np, tb).
Inputs are read from MASS_SPEC_INPUT_ROOT (default: this checkout); outputs go to --out only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
BUNDLE = INPUT / "build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df"
BASE = INPUT / "build/quickscreen/base"
SCORERS = ("frag2", "glacier", "analogue", "poolstruct")
KEY = ["condition", "molecule_id", "candidate_key"]
VARIANTS = ("ordinary", "kept", "resampled")
SUFFIX = {"ordinary": "t1_top300", "kept": "t1_retier_top300", "resampled": "t1_retier_resample_top300"}
KEEP_IDS = "build/rankers/regroup/dev_glacier_clean.txt"
EXCLUSIONS = ["benchmark/frozen/exclude_keys.txt", "benchmark/frozen/exclude_alias_keys.txt"]
GROUPS = ("class1_refs", "class2_A", "class2_B", "regrouped_kept", "regrouped_resampled")
BOOT, SEED = 2000, 0
P1, P2A, P2B = 0.19, 0.28, 0.16  # the board's shares (results/kaggle/README.md); P2B the 3 November reading's


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pairs(values) -> dict:
    out = {}
    for v in values or []:
        k, _, p = v.partition("=")
        if not p:
            raise SystemExit(f"expected NAME=FILE, got {v}")
        out[k] = Path(p).resolve()
    return out


def block(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if not set(KEY) <= set(df.columns):
        raise SystemExit(f"{path}: needs the key columns {KEY}")
    for c in KEY:
        df[c] = df[c].astype(str)
    if df.duplicated(KEY).any():
        raise SystemExit(f"{path}: duplicate keys")
    cols = [c for c in df.columns if c not in KEY]
    values = df[cols].to_numpy(np.float64)
    if np.isinf(values).any():
        raise SystemExit(f"{path}: infinite values (use NaN for missing)")
    return df


def add_block(frame: pd.DataFrame, path: Path, what: str) -> tuple[pd.DataFrame, list[str]]:
    b = block(path)
    cols = [c for c in b.columns if c not in KEY]
    clash = set(cols) & set(frame.columns)
    if clash:
        raise SystemExit(f"{path}: columns already in the {what} table: {sorted(clash)}")
    out = frame.merge(b, on=KEY, how="left", validate="one_to_one", indicator=True, sort=False)
    missing = int((out["_merge"] != "both").sum())
    if missing:
        raise SystemExit(f"{path}: {missing} of {len(out)} {what} rows have no row in the block")
    return out.drop(columns="_merge"), cols


def bundle_inputs() -> dict:
    """The champion recipe's fit-stage inputs on the baseline bundle (labtools/recipes/champion.py)."""
    inputs = {"candidates": BUNDLE / "candidates_t2_ordinary/candidates.parquet",
              "retier_candidates": BUNDLE / "candidates_t2_resampled/candidates.parquet",
              "train_ids": BUNDLE / "policy/train_ids.txt", "exclude_ids": BUNDLE / "policy/train_exclude_ids.txt"}
    for prefix, variant in (("", "ordinary"), ("retier_", "resampled")):
        for s in SCORERS:
            inputs[f"{prefix}features_{s}"] = BUNDLE / f"features_t2_{s}_{variant}/features.parquet"
    return {k: str(v) for k, v in inputs.items()}


def fit(a) -> None:
    import benchmark.merge_rerank as mr
    from labtools.artifacts import atomic_json, file_hash
    from labtools.stages.common import ids
    from labtools.stages.stack_fit import FrameTier, _training_frame, legacy_settings
    from predict.rerank import TreeModel, export_xgb
    from rankers import regroup
    t0 = time.time()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    champion = json.loads((BUNDLE / "model/model.json").read_text())
    meta = champion["meta"]
    features = [f for f in champion["features"] if f not in set(a.drop or [])]
    unknown = set(a.drop or []) - set(champion["features"])
    if unknown:
        raise SystemExit(f"--drop names columns the champion does not have: {sorted(unknown)}")
    inputs = bundle_inputs()
    allowed, forbidden = ids(inputs["train_ids"]), ids(inputs["exclude_ids"])
    if a.train_ids:
        allowed = allowed & ids(a.train_ids)
    frame = _training_frame(inputs, allowed, forbidden, meta["top"])
    rframe = _training_frame(inputs, allowed, forbidden, meta["top"], True)
    blocks, new = pairs(a.t2), []
    if blocks:
        if set(blocks) != {"ordinary", "resampled"}:
            raise SystemExit("--t2 needs ordinary=FILE and resampled=FILE")
        frame, new = add_block(frame, blocks["ordinary"], "tier-2 ordinary")
        rframe, rnew = add_block(rframe, blocks["resampled"], "tier-2 resampled")
        if rnew != new:
            raise SystemExit("the two tier-2 blocks must have the same columns in the same order")
    features = features + new
    if not set(rframe.molecule_id) <= set(frame.molecule_id):
        raise SystemExit("regrouped molecules outside the ordinary rows")
    for f in (frame, rframe):
        if np.isinf(f[features].to_numpy(np.float64)).any():
            raise SystemExit("infinite training feature values")
    plain = FrameTier(frame, set(frame.molecule_id), features)
    retier = FrameTier(rframe, set(rframe.molecule_id), features)
    aug = regroup.Augmented(plain, retier, meta["retier_weight_share"])
    weights_note = None
    if a.molecule_weights:
        w = pd.read_parquet(a.molecule_weights) if str(a.molecule_weights).endswith(".parquet") else pd.read_csv(a.molecule_weights)
        w = dict(zip(w["molecule_id"].astype(str), w["weight"].astype(float)))
        mult = np.array([w.get(m, 1.0) for m in plain.ids], np.float64)[aug.mol]
        if not np.isfinite(mult).all() or (mult <= 0).any():
            raise SystemExit("molecule weights must be positive and finite")
        base_weights = aug.weights
        aug.weights = lambda class2: base_weights(class2) * mult  # one weight per query: its molecule's multiplier
        weights_note = {"file": str(a.molecule_weights), "sha256": file_hash(a.molecule_weights),
                        "molecules_named": int(sum(m in w for m in plain.ids)), "min": float(mult.min()), "max": float(mult.max())}
    log(f"{plain.n} ordinary rows of {len(plain.ids)} molecules, {retier.n} regrouped rows of {len(retier.ids)}; "
        f"{len(features)} features ({len(new)} new); threads {a.threads}")
    setting, pv = meta["setting"], meta["plain_validation"]
    if not a.rounds and not a.select_rounds:
        base_fit = Path(a.base).resolve() / "fit.json"
        if not base_fit.exists():
            raise SystemExit(f"no base arm at {base_fit}: fit it with --select-rounds, or pass --rounds")
        a.rounds = int(json.loads(base_fit.read_text())["rounds"])
        log(f"rounds fixed at the base arm's {a.rounds}")
    with legacy_settings(meta["max_rounds"], a.threads):
        if a.seed is not None:
            mr.XGB_FIXED = {**mr.XGB_FIXED, "seed": a.seed}  # restored by legacy_settings
        if a.rounds:
            import xgboost as xgb
            tr = aug.trained
            params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED, **setting}
            d, _ = mr.dmatrix(aug.matrix(features)[tr], aug.y[tr].astype(int), aug.weights(2.0)[tr], aug.group[tr], "rank:ndcg", features)
            fitted, rounds, metric = mr.Fitted(xgb.train(params, d, a.rounds), features), a.rounds, None
        else:
            fitted, rounds, metric = regroup.fit_rows(aug, features, setting, 2.0, "rank:ndcg", plain_validation=pv)
    model = export_xgb(fitted.model, features, {
        "top": meta["top"], "table_tag": None, "rounds": rounds, "setting": setting, "objective": "rank:ndcg",
        "weighting": "2:1", "variant": "A", "trained_on": "tier 2, quick screen (rankers/quickscreen.py: the recipe's final refit only)",
        "retier_train": "resample", "retier_weight_share": meta["retier_weight_share"], "max_rounds": meta["max_rounds"],
        "plain_validation": pv})
    matrix = aug.matrix(features)
    if not np.allclose(TreeModel(model).raw(matrix), fitted.raw(matrix), atol=1e-5, rtol=0):
        raise SystemExit("exported model differs from the fitted booster")
    atomic_json(out / "model.json", model)
    gain = fitted.model.get_score(importance_type="total_gain")
    gain = {(features[int(k[1:])] if k not in features and k[1:].isdigit() else k): float(v) for k, v in gain.items()}
    total = sum(gain.values()) or 1.0
    record = {"what": "quick-screen fit (rankers/quickscreen.py fit)", "features": features, "new_columns": new,
              "dropped": sorted(a.drop or []), "rounds": rounds, "rounds_fixed": bool(a.rounds), "inner_metric": metric,
              "threads": a.threads, "seed": 0 if a.seed is None else a.seed, "training_molecules": len(plain.ids), "regrouped_molecules": len(retier.ids),
              "rows": {"ordinary": plain.n, "regrouped": retier.n}, "molecule_weights": weights_note,
              "train_ids": str(a.train_ids) if a.train_ids else None,
              "gain_share_new": round(sum(gain.get(c, 0.0) for c in new) / total, 5),
              "gain_share": {c: round(gain.get(c, 0.0) / total, 5) for c in sorted(gain, key=gain.get, reverse=True)[:25]},
              "gain_share_each_new": {c: round(gain.get(c, 0.0) / total, 5) for c in new},
              "blocks": {k: {"path": str(p), "sha256": file_hash(p)} for k, p in blocks.items()},
              "bundle": str(BUNDLE), "seconds": round(time.time() - t0, 1)}
    atomic_json(out / "fit.json", record)
    log(f"rounds {rounds}, new columns' gain share {record['gain_share_new']}, {record['seconds']} s -> {out / 'model.json'}")


def joined_tables(out: Path, blocks: dict, keep: set, name: str = "tables") -> dict:
    """The three dev tables' extra columns in one file per variant: the four scorers' columns (the suite's score tables)
    and the candidate's blocks, over the class1 and class2 rows of the kept dev molecules."""
    paths = {}
    (out / name).mkdir(parents=True, exist_ok=True)
    for v in VARIANTS:
        df = pd.read_parquet(INPUT / f"build/merge/rerank_{SUFFIX[v]}.parquet", columns=KEY)
        for c in KEY:
            df[c] = df[c].astype(str)
        df = df[df.molecule_id.isin(keep) & df.condition.isin(["class1", "class2"])].reset_index(drop=True)
        for s in SCORERS:
            t = pd.read_parquet(INPUT / f"build/rankers/{s}/scores_{SUFFIX[v]}.parquet")
            for c in KEY:
                t[c] = t[c].astype(str)
            df = df.merge(t, on=KEY, how="left", validate="one_to_one", indicator=True, sort=False)
            if (df["_merge"] != "both").any():
                raise SystemExit(f"{s}: score rows missing for {v}")
            df = df.drop(columns="_merge")
        if v in blocks:
            df, _ = add_block(df, blocks[v], f"tier-1 {v}")
        paths[v] = out / name / f"{v}.parquet"
        df.to_parquet(paths[v], index=False)
    return paths


def spec(name: str, model: Path, tables: dict, keep_ids: str = KEEP_IDS) -> dict:
    return {"version": 1, "name": name, "model": str(model), "scores": {v: str(p) for v, p in tables.items()},
            "keep_ids": keep_ids, "training_exclusions": EXCLUSIONS}


def boot_mean(parts: list[tuple[np.ndarray, float]]) -> list[float]:
    """The 95 % interval of sum_i weight_i * mean(d_i): each part's molecules resampled independently (seed SEED)."""
    rng = np.random.default_rng(SEED)
    total = np.zeros(BOOT)
    for d, w in parts:
        idx = rng.integers(0, len(d), size=(BOOT, len(d)))
        total += w * d[idx].mean(axis=1)
    return [round(float(np.percentile(total, 2.5)), 4), round(float(np.percentile(total, 97.5)), 4)]


def read(a) -> None:
    from labtools.artifacts import atomic_json
    from labtools.evaluate import evaluate, ids_file
    from rankers import realistic as R
    out = Path(a.out).resolve()
    base = Path(a.base).resolve()
    if not (out / "model.json").exists() or not (base / "model.json").exists():
        raise SystemExit("fit first: model.json is missing in --out or --base")
    t0 = time.time()
    keep_path = Path(a.keep_ids) if a.keep_ids else INPUT / KEEP_IDS
    keep_path = keep_path if keep_path.is_absolute() else INPUT / keep_path
    default_set = keep_path.resolve() == (INPUT / KEEP_IDS).resolve()
    if not default_set and not a.tag:
        raise SystemExit("--keep-ids needs --tag")
    tag = "" if default_set else "_" + a.tag
    keep = ids_file(keep_path)
    features = json.loads((out / "model.json").read_text())["features"]
    base_features = json.loads((base / "model.json").read_text())["features"]
    if not default_set and any(f.startswith("glacier_") for f in features + base_features):
        raise SystemExit("another molecule set is for arms without GLACIER's columns: GLACIER saw the other dev molecules in training")
    blocks = pairs(a.t1)
    new = json.loads((out / "fit.json").read_text())["new_columns"]
    if new and set(blocks) != set(VARIANTS):
        raise SystemExit("the model has new columns: --t1 needs ordinary=, kept= and resampled= blocks")
    tables = joined_tables(out, blocks, keep, "tables" + tag)
    base_tables = {v: base / "tables" / f"{v}.parquet" for v in VARIANTS}
    if not default_set:
        base_tables = joined_tables(out, {}, keep, "base_tables" + tag)  # the base's own columns over this set, kept in --out
    elif not all(p.exists() for p in base_tables.values()):
        base_tables = joined_tables(base, {}, keep)
    suite = json.loads((ROOT / "suites/dev-v2-top300.json").read_text())
    result = evaluate(spec(out.name, out / "model.json", tables, str(keep_path)),
                      spec("quickscreen-base", base / "model.json", base_tables, str(keep_path)),
                      suite, out / ("evaluation" + tag), input_root=INPUT)
    refs = pd.read_parquet(INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    doc = {"what": "quick-screen read (rankers/quickscreen.py read): candidate - base, both quick fits", "candidate": str(out),
           "base": str(base), "keep_ids": str(keep_path), "groups": {}, "test_like": {}, "slices": {},
           "note": "dev-v2-top300 over the molecules of keep_ids (default: the GLACIER-clean dev molecules); "
           "test_like: the same paired differences over molecules with refs == '0' (no other reference spectrum); "
           "slices: the groups per query slice (gnps, np: the Enveda natural-product examples, tb)"}
    diffs, parts = {}, {}
    name_of = {"class1_refs": R.CLASS1, "class2_A": R.CLASS2A, "regrouped_kept": R.REGROUPED, "regrouped_resampled": R.REGROUPED_RESAMPLED}
    for g in GROUPS:
        pm = pd.DataFrame(result["per_molecule"][g])
        d = (pm["candidate_rr"] - pm["baseline_rr"]).to_numpy(np.float64)
        mol = pm["molecule_id"].astype(str).to_numpy()
        r = result["readings"][g]
        doc["groups"][g] = {"n": r["n"], "base_mrr": round(r["baseline_mrr"], 4), "candidate_mrr": round(r["candidate_mrr"], 4),
                            "delta": round(r["paired"]["difference"], 4), "ci95": [round(x, 4) for x in r["paired"]["ci95"]],
                            "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
        if g in name_of:
            parts[name_of[g]] = (mol, d)
        for value, st in result["slices"][g].get("slice", {}).items():
            doc["slices"][f"{g}_{value}"] = {"n": st["n"], "base_mrr": round(st["baseline_mrr"], 4), "candidate_mrr": round(st["candidate_mrr"], 4),
                                             "delta": round(st["paired"]["difference"], 4), "ci95": [round(x, 4) for x in st["paired"]["ci95"]]}
        if g != "class1_refs":
            zero = np.array([refs.get(m) == "0" for m in mol])
            diffs[g] = d[zero]
            doc["test_like"][g + "_refs0"] = {
                "n": int(zero.sum()), "base_mrr": round(float(pm["baseline_rr"].to_numpy()[zero].mean()), 4),
                "candidate_mrr": round(float(pm["candidate_rr"].to_numpy()[zero].mean()), 4),
                "delta": round(float(d[zero].mean()), 4), "ci95": boot_mean([(d[zero], 1.0)]),
                "better": int((d[zero] > 0).sum()), "worse": int((d[zero] < 0).sum())}
        else:
            diffs[g] = d
    doc["expected_board"] = {term: R.board_reading(parts, regrouped=term) for term in ("kept", "resampled", "mean")}
    regrouped0 = (diffs["regrouped_kept"] + diffs["regrouped_resampled"]) / 2.0  # the same molecules in the same order
    doc["test_like"]["board"] = {
        "definition": f"{P1} x class1_refs + {P2A} x class2_A (refs 0) + {P2B} x mean of the two regrouped tables (refs 0)",
        "delta": round(P1 * float(diffs["class1_refs"].mean()) + P2A * float(diffs["class2_A"].mean()) + P2B * float(regrouped0.mean()), 4),
        "ci95": boot_mean([(diffs["class1_refs"], P1), (diffs["class2_A"], P2A), (regrouped0, P2B)])}
    doc["seconds"] = round(time.time() - t0, 1)
    atomic_json(out / f"screen{tag}.json", doc)
    lines = ["| group | n | base | candidate | delta [95 %] | better / worse |", "|---|---|---|---|---|---|"]
    for name, g in list(doc["groups"].items()) + list((k, v) for k, v in doc["test_like"].items() if k != "board"):
        lines.append(f"| {name} | {g['n']} | {g['base_mrr']:.4f} | {g['candidate_mrr']:.4f} | {g['delta']:+.4f} [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] | {g['better']} / {g['worse']} |")
    mean = doc["expected_board"]["mean"]
    lines += ["", "Expected board delta (headline groups, regrouped term the mean of the two tables): " +
              ", ".join(f"p2B {k}: {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in mean.items() if v),
              f"Test-like board delta ({doc['test_like']['board']['definition']}): {doc['test_like']['board']['delta']:+.4f} "
              f"[{doc['test_like']['board']['ci95'][0]:+.4f}, {doc['test_like']['board']['ci95'][1]:+.4f}]"]
    lines += ["", "| group, slice | n | base | candidate | delta [95 %] |", "|---|---|---|---|---|"]
    for name, g in doc["slices"].items():
        lines.append(f"| {name} | {g['n']} | {g['base_mrr']:.4f} | {g['candidate_mrr']:.4f} | {g['delta']:+.4f} [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] |")
    (out / f"screen{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    log(f"read in {doc['seconds']} s -> {out / f'screen{tag}.json'}")


def bag(a) -> None:
    """The average of several fits as one model: the trees of all of them, each leaf value divided by their number."""
    from labtools.artifacts import atomic_json
    from predict.rerank import TreeModel
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    dirs = [Path(m).resolve() for m in a.models]
    models = [json.loads((d / "model.json").read_text()) for d in dirs]
    fits = [json.loads((d / "fit.json").read_text()) for d in dirs]
    n = len(models)
    if n < 2 or any(m["features"] != models[0]["features"] or m["objective"] != models[0]["objective"] for m in models):
        raise SystemExit("bag needs at least two fits with the same features and objective")
    trees = [{**t, "value": [v / n for v in t["value"]]} for m in models for t in m["trees"]]
    doc = {**models[0], "trees": trees, "n_trees": len(trees),
           "base_score": float(np.mean([m["base_score"] for m in models])), "base_margin": float(np.mean([m["base_margin"] for m in models])),
           "meta": {**models[0]["meta"], "bag": {"models": [str(d) for d in dirs], "seeds": [f.get("seed") for f in fits]}}}
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, len(doc["features"])))
    mean = np.mean([TreeModel(m).raw(X) for m in models], axis=0)
    if not np.allclose(TreeModel(doc).raw(X), mean, atol=1e-5, rtol=0):
        raise SystemExit("the bagged model is not the mean of its members")
    atomic_json(out / "model.json", doc)
    atomic_json(out / "fit.json", {**fits[0], "what": "quick-screen bag (rankers/quickscreen.py bag): the mean of the listed fits",
                                   "members": [str(d) for d in dirs], "seeds": [f.get("seed") for f in fits],
                                   "rounds": [f["rounds"] for f in fits], "seconds": sum(f["seconds"] for f in fits)})
    log(f"{n} models, {len(trees)} trees -> {out / 'model.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--out", required=True, help="a new directory for model.json and fit.json")
    f.add_argument("--t2", nargs="*", help="ordinary=FILE resampled=FILE: the tier-2 blocks of the new columns")
    f.add_argument("--drop", nargs="*", help="base columns to leave out of the candidate")
    f.add_argument("--molecule-weights", help="a parquet or CSV with molecule_id and weight: per-molecule multipliers of the query weights")
    f.add_argument("--train-ids", help="a file of molecule ids: train on these only (intersected with the bundle's training ids)")
    f.add_argument("--rounds", type=int, default=0, help="fix the rounds (default: the base arm's, from --base)")
    f.add_argument("--select-rounds", action="store_true", help="choose the rounds on the inner validation split, as the recipe does (the base arm)")
    f.add_argument("--base", default=str(BASE), help="the base arm's fit directory, for its rounds")
    f.add_argument("--threads", type=int, default=8, help="XGBoost threads, a numeric: the same for both arms (the base used 8)")
    f.add_argument("--seed", type=int, default=None, help="XGBoost's seed (default: the recipe's 0)")
    r = sub.add_parser("read")
    r.add_argument("--out", required=True, help="the candidate's fit directory; evaluation/, tables/ and screen.json are written there")
    r.add_argument("--base", default=str(BASE), help="the base arm's fit directory")
    r.add_argument("--t1", nargs="*", help="ordinary=FILE kept=FILE resampled=FILE: the tier-1 blocks of the new columns")
    r.add_argument("--keep-ids", help="read over these dev molecules instead of the GLACIER-clean ones (arms without glacier_* columns only)")
    r.add_argument("--tag", help="with --keep-ids: the suffix of this read's outputs (screen_TAG.json, evaluation_TAG/)")
    b = sub.add_parser("bag")
    b.add_argument("--out", required=True, help="a new directory for the averaged model.json and fit.json")
    b.add_argument("--models", nargs="+", required=True, help="fit directories to average")
    a = ap.parse_args()
    {"fit": fit, "read": read, "bag": bag}[a.command](a)


if __name__ == "__main__":
    main()
