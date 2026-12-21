"""gap2-npfit: are natural-product training lists worth more to natural products than gnps lists? (the second gap
round, 6 November 2026)

Question. With GLACIER-free arms, do trees fitted on tier 2 plus the gnps dev lists plus natural-product dev lists
read better on held-out natural-product molecules than trees fitted on tier 2 plus the gnps dev lists alone?

Design (fixed in build/lab/task.md before the run; one candidate, no tuning). Every fit: the champion's columns
without GLACIER's seven (85), 720 rounds, 8 threads, seed 0, the regrouped lists held at 0.2 of the class-2 weight
(rankers.gap_crossfit2.crossfit2.Reweighted).
- molecules read: the dev molecules of the np (171) and tb (17) slices, all would-be A;
- arm G: tier 2 plus every gnps-slice dev molecule that is would-be A or B, the frames of gap-transfer's gnps_ng;
- arm N, cross-fitted: five folds over the 188 np and tb molecules (seed 0, stratified by slice); fold k's model is
  arm G's rows plus all rows of the ordinary table (five conditions) of the np and tb molecules outside fold k;
- reading: each molecule's class-1 and class-2 lists scored by arm G's model and by its own fold's arm-N model with
  labtools.evaluate.score_frame (as gap-transfer's read); paired differences N minus G, bootstrap over molecules;
- checks: no molecule is read by a model with its rows in training (asserted per fit and again at the read); arm G's
  rows at the recipe's weight (G_recipe) must give gap-transfer's gnps_ng trees; the reader must reproduce the quick
  screen's recorded ranks and gap-transfer's.

  python -I rankers/gap2_npfit/npfit.py prep        # population, folds, frames, checks (once)
  python -I rankers/gap2_npfit/npfit.py fit ARM     # G, G_recipe, N0 .. N4 (one process each)
  python -I rankers/gap2_npfit/npfit.py read        # build/gap2_npfit/read.json
  python -I rankers/gap2_npfit/npfit.py report      # results/gap2/npfit/npfit.json and screen.md

Inputs are read from MASS_SPEC_INPUT_ROOT; outputs go to build/gap2_npfit and results/gap2/npfit only.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers import quickscreen as Q  # noqa: E402
from rankers.gap_crossfit import crossfit as C  # noqa: E402
from rankers.gap_transfer import transfer as T  # noqa: E402

OUT = ROOT / "build/gap2_npfit"
RESULTS = ROOT / "results/gap2/npfit"
IDS = OUT / "np_tb_ids.txt"
FOLDS, SEED, ROUNDS, THREADS, SHARE = 5, 0, 720, 8, 0.2
ARMS = ("G", "G_recipe") + tuple(f"N{k}" for k in range(FOLDS))
FRAMES = ("t2_plain", "t2_regrouped", "gnps_plain", "gnps_regrouped", "held_plain")
TRANSFER_BUILD = Q.INPUT.parent / "mass-spec-gap-transfer/build"  # gap-transfer's models and per-molecule rows (read only)
TRANSFER_RECORD = ROOT / "results/gap/transfer/transfer.json"
NULL = Q.INPUT / "build/quickscreen/null_random_r720"
READ_GROUPS = {"class1_refs": "class1", "class2_A": "class2"}
P1, P2A = Q.P1, Q.P2A


def features_ng() -> tuple[dict, list[str]]:
    meta, champion_features = C.champion()
    features = [f for f in champion_features if f not in T.GLACIER]
    if len(features) != 85 or len(champion_features) != 92:
        raise SystemExit(f"{len(features)} features without GLACIER's, the brief says 85")
    if meta["retier_weight_share"] != SHARE:
        raise SystemExit(f"the recipe's share is {meta['retier_weight_share']}, the brief says {SHARE}")
    return meta, features


def prep(a) -> None:
    from sklearn.model_selection import StratifiedKFold
    from labtools.artifacts import atomic_json, file_hash
    from labtools.stages.common import ids, joined
    from labtools.stages.stack_fit import _training_frame
    from rankers import realistic as R
    t0 = time.time()
    (OUT / "frames").mkdir(parents=True, exist_ok=False)
    meta, features = features_ng()
    cols = Q.KEY + ["position", "is_answer"] + features
    pop = T.population()  # tier-1 dev molecules only: the final slice is removed by id
    gnps = pop[(pop.slice == "gnps") & pop.would_be.isin(["A", "B"])].reset_index(drop=True)
    held = pop[pop.slice.isin(["np", "tb"])].reset_index(drop=True)
    if held.slice.value_counts().to_dict() != {"np": 171, "tb": 17} or set(held.would_be) != {"A"}:
        raise SystemExit(f"the np and tb dev molecules: {held.slice.value_counts().to_dict()}, {held.would_be.value_counts().to_dict()}")
    fold = np.full(len(held), -1)
    for k, (_, te) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(np.zeros((len(held), 1)), held.slice.to_numpy())):
        fold[te] = k
    held["fold"] = fold
    held_ids, gnps_ids = set(held.molecule_id), set(gnps.molecule_id)
    IDS.write_text("# gap2-npfit: the dev molecules of the np and tb slices (rankers/gap2_npfit/npfit.py prep)\n" + "\n".join(sorted(held_ids)) + "\n")
    theirs = TRANSFER_BUILD / "gap_transfer/np_tb_ids.txt"
    same_ids = (theirs.read_text().split("\n", 1)[1] == IDS.read_text().split("\n", 1)[1]) if theirs.exists() else None
    if same_ids is False:
        raise SystemExit("the np and tb molecules differ from gap-transfer's")

    inputs = Q.bundle_inputs()
    allowed, forbidden = ids(inputs["train_ids"]), ids(inputs["exclude_ids"])
    frames = {"t2_plain": _training_frame(inputs, allowed, forbidden, meta["top"]),
              "t2_regrouped": _training_frame(inputs, allowed, forbidden, meta["top"], True)}
    if (set(frames["t2_plain"].molecule_id) | set(frames["t2_regrouped"].molecule_id) | allowed) & set(pop.molecule_id):
        raise SystemExit("a tier-1 dev molecule id among the tier-2 ids")
    plain = joined(C.t1_inputs("ordinary"))
    plain["molecule_id"] = plain.molecule_id.astype(str)
    frames["gnps_plain"] = plain[plain.molecule_id.isin(gnps_ids)].reset_index(drop=True)
    frames["held_plain"] = plain[plain.molecule_id.isin(held_ids)].reset_index(drop=True)
    del plain
    regrouped = joined(C.t1_inputs("resampled"))
    regrouped["molecule_id"] = regrouped.molecule_id.astype(str)
    frames["gnps_regrouped"] = regrouped[regrouped.molecule_id.isin(set(gnps.molecule_id[gnps.would_be == "B"]))].reset_index(drop=True)
    held_regrouped = int(regrouped.molecule_id.isin(held_ids).sum())
    del regrouped
    for name in ("gnps_plain", "gnps_regrouped", "held_plain"):
        f = frames[name]
        if not pd.api.types.is_bool_dtype(f.is_answer) or f.is_answer.isna().any() or (f.position > meta["top"]).any():
            raise SystemExit(f"{name}: labels or positions outside the model's scope")
        if not R.dev_mask(f.molecule_id.unique()).all():
            raise SystemExit(f"{name}: a final-slice molecule")
    for name, f in frames.items():
        if np.isinf(f[features].to_numpy(np.float64)).any():
            raise SystemExit(f"{name}: infinite feature values")
    if set(frames["gnps_regrouped"].condition) != {"class2"}:
        raise SystemExit("the tier-1 regrouped lists are class2 only")
    if set(frames["gnps_plain"].molecule_id) != gnps_ids or set(frames["held_plain"].molecule_id) != held_ids:
        raise SystemExit("a gnps or np/tb dev molecule has no row in the tier-1 ordinary table")
    t2_keys = pd.read_parquet(Q.INPUT / "build/benchmark/tier2_answers.parquet", columns=["molecule_id", "molecule_key"])
    t2_keys = set(t2_keys.molecule_key[t2_keys.molecule_id.astype(str).isin(set(frames["t2_plain"].molecule_id))].astype(str))
    key = held.molecule_key.astype(str)
    dup = held[key.duplicated(keep=False)]
    across = sorted(m for m, kk, f in zip(dup.molecule_id, dup.molecule_key.astype(str), dup.fold)
                    if (dup.fold[dup.molecule_key.astype(str) == kk] != f).any())
    checks = {
        "np_tb_ids_equal_gap_transfers": same_ids,
        "tier1_tier2_id_collisions": 0,
        "final_slice_molecules_in_tier1_frames": 0,
        "np_tb_rows_in_the_regrouped_table": held_regrouped,
        "held_plain_conditions": frames["held_plain"].condition.value_counts().to_dict(),
        "gnps_plain_conditions": frames["gnps_plain"].condition.value_counts().to_dict(),
        "held_sharing_molecule_key_with_tier2_training": sorted(held.molecule_id[key.isin(t2_keys)]),
        "held_sharing_molecule_key_with_gnps_training": sorted(held.molecule_id[key.isin(set(gnps.molecule_key.astype(str)))]),
        "held_molecules_with_a_duplicated_molecule_key": sorted(dup.molecule_id),
        "held_molecules_whose_molecule_key_is_in_another_fold": across,
    }
    for name, f in frames.items():
        f[cols].to_parquet(OUT / "frames" / f"{name}.parquet", index=False)
    doc = {"what": "gap2-npfit population, folds and frames (rankers/gap2_npfit/npfit.py prep)", "folds": FOLDS, "seed": SEED,
           "stratified_by": "slice (sklearn StratifiedKFold, shuffle, over the sorted molecule ids)",
           "gnps_would_be": gnps.would_be.value_counts().to_dict(), "held_slices": held.slice.value_counts().to_dict(),
           "held_refs0": int(held.refs0.sum()),
           "slices_per_fold": {str(k): held.slice[held.fold == k].value_counts().to_dict() for k in range(FOLDS)},
           "rows": {name: int(len(f)) for name, f in frames.items()},
           "molecules": {name: int(f.molecule_id.nunique()) for name, f in frames.items()},
           "checks": checks, "ids_file": {"path": str(IDS), "sha256": file_hash(IDS), "n": len(held_ids)},
           "fold": dict(zip(held.molecule_id, (int(k) for k in held.fold))),
           "slice": dict(zip(held.molecule_id, held.slice)), "seconds": round(time.time() - t0, 1)}
    atomic_json(OUT / "folds.json", doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ("fold", "slice")}, indent=1), flush=True)


def fit(a) -> None:
    import xgboost as xgb
    import benchmark.merge_rerank as mr
    from labtools.artifacts import atomic_json, file_hash
    from labtools.stages.stack_fit import FrameTier, legacy_settings
    from predict.rerank import TreeModel, export_xgb
    from rankers import regroup
    from rankers.gap_crossfit2 import crossfit2 as C2
    t0 = time.time()
    arm = a.arm
    out = OUT / arm
    out.mkdir(parents=True, exist_ok=False)
    meta, features = features_ng()
    fold_of = json.loads((OUT / "folds.json").read_text())["fold"]
    held_ids = set(fold_of)
    k = int(arm[1:]) if arm.startswith("N") else None
    reads = held_ids if k is None else {m for m, f in fold_of.items() if f == k}  # the molecules this model reads
    train_held = held_ids - reads
    f = {name: pd.read_parquet(OUT / "frames" / f"{name}.parquet") for name in FRAMES}
    parts = [f["t2_plain"], f["gnps_plain"]]
    if train_held:
        hp = f["held_plain"][f["held_plain"].molecule_id.isin(train_held)]
        if set(hp.molecule_id) != train_held:
            raise SystemExit("a training np or tb molecule has no rows")
        parts.append(hp)
    frame = pd.concat(parts, ignore_index=True)
    rframe = pd.concat([f["t2_regrouped"], f["gnps_regrouped"]], ignore_index=True)
    in_training = (set(frame.molecule_id) | set(rframe.molecule_id)) & reads
    if in_training or not reads:
        raise SystemExit(f"{len(in_training)} molecules this model reads have a row in its training frame")
    held_rows = int(len(parts[2])) if train_held else 0
    plain_t, retier_t = FrameTier(frame, set(frame.molecule_id), features), FrameTier(rframe, set(rframe.molecule_id), features)
    # memory only (the box ran out of it on the first launch): the tiers keep their own matrices, so the loaded tables go
    plain_t.frame = retier_t.frame = None
    del f, parts, frame, rframe
    gc.collect()
    recipe = arm == "G_recipe"  # the check against gap-transfer's gnps_ng: the recipe's weight, not rescaled
    aug = (regroup.Augmented if recipe else C2.Reweighted)(plain_t, retier_t, SHARE)
    Q.log(f"{arm}: {plain_t.n} plain rows of {len(plain_t.ids)} molecules ({len(train_held)} np or tb), {retier_t.n} regrouped rows of "
          f"{len(retier_t.ids)}; {len(features)} features, {ROUNDS} rounds, {THREADS} threads")
    setting = meta["setting"]
    with legacy_settings(meta["max_rounds"], THREADS):  # as rankers/gap_transfer/transfer.py fit
        tr = aug.trained
        params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED, **setting}
        weights = aug.weights(2.0)
        weight_record = None if recipe else dict(C2.LAST)
        d, _ = mr.dmatrix(aug.matrix(features)[tr], aug.y[tr].astype(int), weights[tr], aug.group[tr], "rank:ndcg", features)
        seed = mr.XGB_FIXED.get("seed", mr.XGB_FIXED.get("random_state"))
        fitted = mr.Fitted(xgb.train(params, d, ROUNDS), features)
    model = export_xgb(fitted.model, features, {
        "top": meta["top"], "table_tag": None, "rounds": ROUNDS, "setting": setting, "objective": "rank:ndcg", "weighting": "2:1",
        "variant": "A", "trained_on": f"gap2-npfit arm {arm} (rankers/gap2_npfit/npfit.py)", "retier_train": "resample",
        "retier_weight_share": SHARE, "max_rounds": meta["max_rounds"], "plain_validation": meta["plain_validation"]})
    matrix = aug.matrix(features)
    if not np.allclose(TreeModel(model).raw(matrix), fitted.raw(matrix), atol=1e-5, rtol=0):
        raise SystemExit("exported model differs from the fitted booster")
    atomic_json(out / "model.json", model)
    gain = fitted.model.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    queries = np.unique(aug.group[tr], return_index=True)[1]
    record = {"what": f"gap2-npfit fit, arm {arm} (rankers/gap2_npfit/npfit.py fit)", "arm": arm, "fold": k,
              "weighting": "the recipe's regrouped query weight 0.5 (rankers.regroup.Augmented)" if recipe else
                           "the regrouped lists at 0.2 of the class-2 weight (rankers.gap_crossfit2.crossfit2.Reweighted)",
              "n_features": len(features), "dropped": sorted(T.GLACIER), "rounds": ROUNDS, "threads": THREADS, "seed": seed, "setting": setting,
              "rows": {"plain": int(plain_t.n), "regrouped": int(retier_t.n), "np_tb_plain": held_rows},
              "molecules": {"plain": len(plain_t.ids), "regrouped": len(retier_t.ids), "np_tb": len(train_held)},
              "np_tb_training_ids": sorted(train_held), "molecules_read": len(reads), "read_molecules_in_training_rows": 0,
              "queries": int(len(queries)), "query_weight_values": sorted({round(float(x), 6) for x in weights[tr][queries]}),
              "weights": weight_record,
              "gain_share": {c: round(gain[c] / total, 5) for c in sorted(gain, key=gain.get, reverse=True)[:25]},
              "model_sha256": file_hash(out / "model.json"), "seconds": round(time.time() - t0, 1)}
    if recipe:
        theirs = TRANSFER_BUILD / "quickscreen/gnps_ng/model.json"
        if theirs.exists():
            a_trees, b_trees = json.loads(theirs.read_text())["trees"], json.loads((out / "model.json").read_text())["trees"]
            record["against_gap_transfer_gnps_ng"] = {"path": str(theirs), "sha256": file_hash(theirs), "n_trees": len(a_trees),
                                                      "trees_identical": bool(a_trees == b_trees)}
        else:
            record["against_gap_transfer_gnps_ng"] = {"path": str(theirs), "skipped": "the file is no longer there"}
    atomic_json(out / "fit.json", record)
    Q.log(f"{arm}: fitted in {record['seconds']} s; weights {weight_record}; check {record.get('against_gap_transfer_gnps_ng')}")
    if recipe and record["against_gap_transfer_gnps_ng"].get("trees_identical") is False:
        raise SystemExit("arm G's rows at the recipe's weight do not give gap-transfer's gnps_ng trees")


def read(a) -> None:
    """class1_refs and class2_A of the np and tb dev molecules: arm G's model and each molecule's own fold's arm-N model,
    as rankers/gap_transfer/transfer.py read (labtools.evaluate.score_frame on the suite's ordinary table)."""
    import pyarrow.parquet as pq
    from labtools.artifacts import atomic_json, file_hash, read_json
    from labtools.evaluate import Inputs, ids_file, metric_keys, score_frame
    from rankers.report import per_molecule
    t0 = time.time()
    target = OUT / "read.json"
    if target.exists():
        raise SystemExit(f"{target} exists: completed evidence is not overwritten")
    folds = json.loads((OUT / "folds.json").read_text())
    fold_of = folds["fold"]
    fits = {arm: json.loads((OUT / arm / "fit.json").read_text()) for arm in ARMS if (OUT / arm / "fit.json").exists()}
    missing = [arm for arm in ("G",) + tuple(f"N{k}" for k in range(FOLDS)) if arm not in fits]
    if missing:
        raise SystemExit(f"arms not fitted: {missing}")
    # no molecule is read by a model with its rows in training
    if fits["G"]["np_tb_training_ids"]:
        raise SystemExit("arm G trained on np or tb molecules")
    for k in range(FOLDS):
        mine = {m for m, f in fold_of.items() if f == k}
        trained = set(fits[f"N{k}"]["np_tb_training_ids"])
        if mine & trained or trained != set(fold_of) - mine:
            raise SystemExit(f"fold {k}: its model's np and tb training molecules are not exactly the other folds'")
    inputs = Inputs(str(Q.INPUT))
    suite = read_json(ROOT / "suites/dev-v2-top300.json")
    keep = ids_file(IDS)
    frozen = read_json(inputs.path(suite["frozen"]))["molecules"]
    ids = sorted((set(frozen) - ids_file(inputs.path(suite["exclude"]))) & keep)  # the evaluator's selection
    if set(ids) != keep or keep != set(fold_of):
        raise SystemExit("an np or tb id is outside the suite's dev selection, or outside the folds")
    metadata = pd.read_parquet(inputs.path(suite["metadata"]))
    metadata["molecule_id"] = metadata["molecule_id"].astype(str)
    wb = pd.read_parquet(inputs.path(suite["would_be"]), columns=["molecule_id", "would_be"]).drop_duplicates()
    wb["molecule_id"] = wb["molecule_id"].astype(str)
    metadata = metadata.merge(wb, on="molecule_id", validate="one_to_one").set_index("molecule_id").loc[ids]
    if set(metadata["slice"]) - {"np", "tb"}:
        raise SystemExit("a molecule outside the np and tb slices")
    selected = {"class1_refs": metadata.index[metadata["refs"].astype(str) != "0"].tolist(),
                "class2_A": metadata.index[metadata["would_be"] == "A"].tolist()}
    keys = metric_keys(suite, inputs)
    df = pq.read_table(inputs.path(suite["tables"]["ordinary"]),
                       filters=[("molecule_id", "in", ids), ("condition", "in", ["class1", "class2"])]).to_pandas()
    df["molecule_id"] = df["molecule_id"].astype(str)
    df = df.reset_index(drop=True)
    if not df["candidate_key"].isin(keys.index).all() or df.duplicated(Q.KEY).any():
        raise SystemExit("candidate missing from the metric-key mapping, or duplicate keys")
    df["_metric_key"] = df["candidate_key"].map(keys)
    tables = Q.joined_tables(OUT, {}, set(ids), "tables_np")
    models = {"G": OUT / "G/model.json", "recorded": Q.BASE / "model.json"}
    models.update({f"N{k}": OUT / f"N{k}/model.json" for k in range(FOLDS)})
    reference = {"G_recipe": OUT / "G_recipe/model.json", "base_ng": TRANSFER_BUILD / "quickscreen/base_ng/model.json"}
    models.update({name: p for name, p in reference.items() if p.exists()})
    scored = {label: score_frame(df, Q.spec(label, path, tables, str(IDS)), "ordinary", inputs, suite["scope"]) for label, path in models.items()}
    row_fold = df["molecule_id"].map(fold_of).to_numpy()
    own = np.zeros(len(df), np.int64)  # arm N: each row's rank by its molecule's own fold's model
    for k in range(FOLDS):
        own[row_fold == k] = np.asarray(scored[f"N{k}"])[row_fold == k]
    ranks = {"N": own, "G": scored["G"], "recorded": scored["recorded"]} | {name: scored[name] for name in reference if name in scored}
    recorded = read_json(NULL / "evaluation/result.json")
    if Path(recorded["baseline"]["model"]).resolve() != (Q.BASE / "model.json").resolve():
        raise SystemExit("the null control's baseline is not the quick screen's base model")
    theirs = TRANSFER_BUILD / "gap_transfer/read_np.json"
    transfer_read = read_json(theirs) if theirs.exists() else None
    doc = {"what": "gap2-npfit read (rankers/gap2_npfit/npfit.py read): arm N (each molecule by its own fold's model) and arm G on the np and "
                   "tb dev molecules, labtools.evaluate.score_frame on the suite's ordinary table; reference arms G_recipe and base_ng "
                   "(gap-transfer's tier-2-only model) beside them",
           "models": {k: {"path": str(p), "sha256": file_hash(p)} for k, p in models.items()},
           "keep_ids": {"path": str(IDS), "sha256": file_hash(IDS), "n": len(ids)},
           "no_molecule_read_by_a_model_trained_on_it": True, "rank_check": {}, "transfer_read_check": {}, "per_molecule": {}}
    for g, cond in READ_GROUPS.items():
        mask = (df["molecule_id"].isin(selected[g]) & (df["condition"] == cond)).to_numpy()
        sub = df[mask].copy().reset_index(drop=True)
        pm = per_molecule(sub, {label: np.asarray(values)[mask] for label, values in ranks.items()}, selected[g])
        pm["retrieved"] = sub.groupby("molecule_id")["is_answer"].any().reindex(selected[g]).fillna(False).astype(bool)
        pm["slice"] = metadata.loc[selected[g], "slice"].to_numpy()
        pm["fold"] = [fold_of[m] for m in selected[g]]
        rec = pd.DataFrame(recorded["per_molecule"][g]).set_index("molecule_id")
        both = [m for m in selected[g] if m in rec.index]
        agree = bool((pm.loc[both, "recorded_rank"].to_numpy() == rec.loc[both, "baseline_rank"].to_numpy()).all()
                     and (pm.loc[both, "retrieved"].to_numpy() == rec.loc[both, "retrieved"].to_numpy()).all())
        doc["rank_check"][g] = {"molecules_compared": len(both), "ranks_and_retrieved_agree": agree}
        if not agree or not both:
            raise SystemExit(f"{g}: this reader's ranks differ from the quick screen's record: {doc['rank_check'][g]}")
        if transfer_read is not None and {"G_recipe", "base_ng"} <= set(ranks):
            tr = pd.DataFrame(transfer_read["per_molecule"][g]).set_index("molecule_id").loc[selected[g]]
            doc["transfer_read_check"][g] = {
                "molecules_compared": len(tr), "source": str(theirs), "sha256": file_hash(theirs),
                "G_recipe_ranks_equal_gnps_ng": bool((pm["G_recipe_rank"].to_numpy() == tr["candidate_rank"].to_numpy()).all()),
                "base_ng_ranks_equal": bool((pm["base_ng_rank"].to_numpy() == tr["baseline_rank"].to_numpy()).all())}
        doc["per_molecule"][g] = pm.drop(columns=["recorded_rank", "recorded_rr"]).reset_index(names="molecule_id").to_dict("records")
    doc["inputs"] = dict(sorted(inputs.identities.items()))
    doc["seconds"] = round(time.time() - t0, 1)
    atomic_json(target, doc)
    Q.log(f"read {len(ids)} molecules in {doc['seconds']} s; rank check {doc['rank_check']}; transfer {doc['transfer_read_check']} -> {target}")


def report(a) -> None:
    import subprocess
    from labtools.artifacts import atomic_json, file_hash
    RESULTS.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "npfit.json").exists():
        raise SystemExit("results/gap2/npfit/npfit.json exists: completed evidence is not overwritten")
    rd = json.loads((OUT / "read.json").read_text())
    folds = json.loads((OUT / "folds.json").read_text())
    fits = {arm: json.loads((OUT / arm / "fit.json").read_text()) for arm in ARMS if (OUT / arm / "fit.json").exists()}
    dup = set(folds["checks"]["held_molecules_whose_molecule_key_is_in_another_fold"])

    def row(pm: pd.DataFrame, cand: str, base: str) -> dict | None:
        if not len(pm) or f"{cand}_rr" not in pm or f"{base}_rr" not in pm:
            return None
        d = (pm[f"{cand}_rr"] - pm[f"{base}_rr"]).to_numpy(np.float64)
        return {"n": int(len(pm)), "base_mrr": round(float(pm[f"{base}_rr"].mean()), 4), "candidate_mrr": round(float(pm[f"{cand}_rr"].mean()), 4),
                "delta": round(float(d.mean()), 4), "ci95": Q.boot_mean([(d, 1.0)]), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                "base_rank1": int((pm[f"{base}_rank"] == 1).sum()), "candidate_rank1": int((pm[f"{cand}_rank"] == 1).sum()),
                "retrieval_recall": round(float(pm.retrieved.mean()), 4)}

    comparisons = {"N_minus_G": ("N", "G"), "G_minus_base_ng": ("G", "base_ng"), "G_recipe_minus_base_ng": ("G_recipe", "base_ng"),
                   "N_minus_base_ng": ("N", "base_ng"), "G_minus_G_recipe": ("G", "G_recipe")}
    doc = {"what": "gap2-npfit: arm N (tier 2 plus the gnps dev lists plus the np and tb dev lists outside the molecule's fold, cross-fitted) "
                   "minus arm G (tier 2 plus the gnps dev lists), GLACIER-free, the regrouped lists at 0.2 of the class-2 weight, read on "
                   "the np and tb dev molecules (rankers/gap2_npfit/npfit.py report)",
           "bootstrap": {"resamples": Q.BOOT, "seed": Q.SEED, "note": "paired, over molecules (rankers.quickscreen.boot_mean)"},
           "comparisons": {name: {"candidate": c, "baseline": b, "readings": {}} for name, (c, b) in comparisons.items()},
           "per_fold_N_minus_G": {}, "two_term_board_np": {}}
    pms = {g: pd.DataFrame(rd["per_molecule"][g]).sort_values("molecule_id").reset_index(drop=True) for g in READ_GROUPS}
    for name, (c, b) in comparisons.items():
        for g, pm in pms.items():
            for s in ("np", "tb"):
                doc["comparisons"][name]["readings"][f"{g}_{s}"] = row(pm[pm["slice"] == s], c, b)
    for g, pm in pms.items():
        doc["per_fold_N_minus_G"][g] = {str(k): {s: (lambda x: {"n": int(len(x)), "delta": round(float((x.N_rr - x.G_rr).mean()), 4) if len(x) else None})(
            pm[(pm["fold"] == k) & (pm["slice"] == s)]) for s in ("np", "tb")} for k in range(FOLDS)}
    if dup:
        doc["N_minus_G_without_molecules_whose_structure_is_in_another_fold"] = {
            "molecules_removed": sorted(dup),
            "readings": {f"{g}_{s}": row(pm[(pm["slice"] == s) & ~pm.molecule_id.isin(dup)], "N", "G") for g, pm in pms.items() for s in ("np", "tb")}}
    # the board's two ordinary terms on np, the same 171 molecules in both groups, resampled together
    one, two = (pms[g][pms[g]["slice"] == "np"].reset_index(drop=True) for g in READ_GROUPS)
    if not (one.molecule_id == two.molecule_id).all():
        raise SystemExit("class 1 and class 2 read other np molecules")
    for name, (c, b) in comparisons.items():
        if f"{c}_rr" in one and f"{b}_rr" in one:
            d = P1 * (one[f"{c}_rr"] - one[f"{b}_rr"]).to_numpy(np.float64) + P2A * (two[f"{c}_rr"] - two[f"{b}_rr"]).to_numpy(np.float64)
            doc["two_term_board_np"][name] = {"definition": f"{P1} x class1_refs + {P2A} x class2_A on np; no regrouped term (no np molecule is would-be B)",
                                              "n": int(len(d)), "delta": round(float(d.mean()), 4), "ci95": Q.boot_mean([(d, 1.0)])}
    transfer = json.loads(TRANSFER_RECORD.read_text())
    doc["gap_transfer"] = {"path": str(TRANSFER_RECORD.relative_to(ROOT)), "sha256": file_hash(TRANSFER_RECORD),
                           "what": "gnps_ng minus base_ng (tier 2 plus the gnps dev lists over tier 2 alone, the recipe's weight), the same molecules",
                           "readings": transfer["readings"]}
    doc["noise_floor"] = {"source": "results/gap/bag/README.md (seed only, measured on the GLACIER-clean dev groups, not on these)",
                          "dev_group": 0.017, "refs0_subset": 0.032, "expected_board_delta": 0.0013, "test_like_board_delta": 0.003}
    doc["reader"] = {k: rd[k] for k in ("what", "models", "keep_ids", "no_molecule_read_by_a_model_trained_on_it", "rank_check", "transfer_read_check")}
    doc["population"] = {k: v for k, v in folds.items() if k not in ("fold", "slice")}
    doc["fits"] = {arm: {k: v for k, v in f.items() if k != "np_tb_training_ids"} for arm, f in fits.items()}
    named = ("s4_rank", "order_score", "poolstruct_np", "analogue_rank", "pop_pmid", "ranker_score")
    doc["gain_share"] = {c: {"G": fits["G"]["gain_share"].get(c),
                             "N_folds_mean": round(float(np.mean([fits[f"N{k}"]["gain_share"].get(c, np.nan) for k in range(FOLDS)])), 5)} for c in named}
    doc["git_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    atomic_json(RESULTS / "npfit.json", doc)

    def cell(v: dict) -> str:
        return f"{v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"

    lines = ["| group, slice | n | arm G | arm N | N minus G [95 %] | better / worse | rank 1: G, N | G minus base_ng (reweighted) | "
             "gap-transfer: gnps_ng minus base_ng |", "|---|---|---|---|---|---|---|---|---|"]
    for key, v in doc["comparisons"]["N_minus_G"]["readings"].items():
        gb, tr = doc["comparisons"]["G_minus_base_ng"]["readings"][key], transfer["readings"][key]
        lines.append(f"| {key} | {v['n']} | {v['base_mrr']:.4f} | {v['candidate_mrr']:.4f} | {cell(v)} | {v['better']} / {v['worse']} "
                     f"| {v['base_rank1']}, {v['candidate_rank1']} | {cell(gb) if gb else 'not read'} | {cell(tr)} |")
    lines += ["", "| the board's two ordinary terms on np (0.19 x class 1 + 0.28 x class 2 would-be A; n 171) | delta [95 %] |", "|---|---|"]
    lines += [f"| {name} | {cell(v)} |" for name, v in doc["two_term_board_np"].items()]
    lines += ["", "Per fold, N minus G (np; tb in brackets):", "", "| group | " + " | ".join(f"fold {k}" for k in range(FOLDS)) + " |",
              "|---|" + "---|" * FOLDS]
    for g, pf in doc["per_fold_N_minus_G"].items():
        lines.append(f"| {g} | " + " | ".join(
            f"{pf[str(k)]['np']['delta']:+.4f}, n {pf[str(k)]['np']['n']} ({pf[str(k)]['tb']['delta']:+.4f}, n {pf[str(k)]['tb']['n']})" for k in range(FOLDS)) + " |")
    (RESULTS / "screen.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("prep")
    f = sub.add_parser("fit")
    f.add_argument("arm", choices=ARMS)
    sub.add_parser("read")
    sub.add_parser("report")
    a = ap.parse_args()
    {"prep": prep, "fit": fit, "read": read, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
