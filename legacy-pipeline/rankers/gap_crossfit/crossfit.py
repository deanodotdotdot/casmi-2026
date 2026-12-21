"""gap-crossfit: train the re-ranker on the timsTOF tier too, cross-fitted (the gap round, 6 November 2026).

Question. Does adding tier-1 dev lists to the trees' training rows, cross-fitted so that no molecule is read by a
model that trained on it, improve the dev groups, and the test-like molecules (refs == "0") in particular?

Design (fixed in build/lab/task.md before the run; one candidate, no tuning):
- molecules: the GLACIER-clean dev molecules that are would-be A or B (379 + 230); five folds, seed 0, stratified by
  would-be tier and refs == "0";
- fold k's model: the quick screen's base training rows (rankers/quickscreen.py fit: tier 2, the regrouped lists at
  the recorded weight share) plus, for the would-be A and B molecules outside fold k, their rows of the bundle's
  tier-1 ordinary table (five conditions) appended to the plain rows and the would-be-B molecules' regrouped lists
  with resampled counts appended to the regrouped rows; the champion's 92 features, the same query weights, 720
  rounds, 8 threads;
- reading: fold k's molecules through labtools.evaluate.evaluate, fold k's model against the shared base model
  (build/quickscreen/base), on the base arm's tables; the five would-be-3 molecules with references are read with
  fold 0's model. The folds' per-molecule rows are concatenated and read as rankers/quickscreen.py read does.

  python -I rankers/gap_crossfit/crossfit.py prep            # population, folds, frames, checks (once)
  python -I rankers/gap_crossfit/crossfit.py fold K          # fit and read fold K (five processes, one per fold)
  python -I rankers/gap_crossfit/crossfit.py report          # results/gap/crossfit/crossfit.json and screen.md
  python -I rankers/gap_crossfit/crossfit.py supplement      # results/gap/crossfit/supplement.json (weights, gain shares)

Inputs are read from MASS_SPEC_INPUT_ROOT; outputs go to build/gap_crossfit and results/gap/crossfit only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers import quickscreen as Q  # noqa: E402

OUT = ROOT / "build/gap_crossfit"
RESULTS = ROOT / "results/gap/crossfit"
FOLDS, SEED, ROUNDS, THREADS = 5, 0, 720, 8
NULL = Q.INPUT / "build/quickscreen/null_random_r720"
FRAMES = ("t2_plain", "t2_regrouped", "t1_plain", "t1_regrouped")
EXPECTED_N = {"class1_refs": 485, "class2_A": 379, "class2_B": 230, "regrouped_kept": 230, "regrouped_resampled": 230}


def champion() -> tuple[dict, list[str]]:
    doc = json.loads((Q.BUNDLE / "model/model.json").read_text())
    return doc["meta"], list(doc["features"])


def population() -> pd.DataFrame:
    """The GLACIER-clean dev molecules with would_be, refs0 and molecule_key, sorted by id (none in the final slice)."""
    from labtools.evaluate import ids_file
    from rankers import realistic as R
    keep = ids_file(Q.INPUT / Q.KEEP_IDS)
    wb = pd.read_parquet(Q.INPUT / "build/merge/features_t1_AB.parquet", columns=["molecule_id", "would_be"]).drop_duplicates()
    meta = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs", "molecule_key"])
    for t in (wb, meta):
        t["molecule_id"] = t["molecule_id"].astype(str)
    m = wb.merge(meta, on="molecule_id", validate="one_to_one")
    m = m[m.molecule_id.isin(keep)].sort_values("molecule_id").reset_index(drop=True)
    if not R.dev_mask(m.molecule_id.to_numpy()).all():
        raise SystemExit("a final-slice molecule in the dev population")
    m["refs0"] = m.refs.astype(str) == "0"
    return m


def t1_inputs(variant: str) -> dict:
    inputs = {"candidates": Q.BUNDLE / f"candidates_{variant}/candidates.parquet"}
    for s in Q.SCORERS:
        inputs[f"features_{s}"] = Q.BUNDLE / f"features_{s}_{variant}/features.parquet"
    return {k: str(v) for k, v in inputs.items()}


def parity(frame: pd.DataFrame, variant: str, features: list[str]) -> dict:
    """The training frame's feature values against the values the reader sees (the suite's table joined with the base
    arm's score table) on the class1 and class2 rows: the largest absolute difference and the rows compared."""
    table = pd.read_parquet(Q.INPUT / f"build/merge/rerank_{Q.SUFFIX[variant]}.parquet")
    scores = pd.read_parquet(Q.BASE / "tables" / f"{variant}.parquet")
    for t in (table, scores):
        for c in Q.KEY:
            t[c] = t[c].astype(str)
    sub = frame[frame.condition.isin(["class1", "class2"])]
    seen = sub[Q.KEY].merge(table, on=Q.KEY, how="left", validate="one_to_one", indicator=True, sort=False)
    missing = int((seen["_merge"] != "both").sum())
    seen = seen.drop(columns="_merge").merge(scores, on=Q.KEY, how="left", validate="one_to_one", indicator=True, sort=False)
    missing += int((seen["_merge"] != "both").sum())
    a, b = sub[features].to_numpy(np.float64), seen[features].to_numpy(np.float64)
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b))
    return {"rows": int(len(sub)), "rows_missing_in_reader_tables": missing, "nan_mismatches": int((np.isnan(a) != np.isnan(b)).sum()),
            "max_abs_difference": float(np.nanmax(diff)) if len(sub) else None,
            "labels_equal": bool((sub.is_answer.to_numpy() == seen.is_answer.to_numpy()).all())}


def prep(a) -> None:
    from sklearn.model_selection import StratifiedKFold
    from labtools.artifacts import atomic_json
    from labtools.stages.common import ids, joined
    from labtools.stages.stack_fit import _training_frame
    t0 = time.time()
    (OUT / "frames").mkdir(parents=True, exist_ok=False)
    meta, features = champion()
    cols = Q.KEY + ["position", "is_answer"] + features
    m = population()
    ab = m[m.would_be.isin(["A", "B"])].reset_index(drop=True)
    counts = ab.would_be.value_counts().to_dict()
    if counts != {"A": 379, "B": 230}:
        raise SystemExit(f"would-be A and B molecules: {counts}, the brief says 379 and 230")
    strata = (ab.would_be + np.where(ab.refs0, "/refs0", "/refs")).to_numpy()
    fold = np.full(len(ab), -1)
    for k, (_, te) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(np.zeros((len(ab), 1)), strata)):
        fold[te] = k
    ab["fold"] = fold
    extra = m[(m.would_be == "3") & ~m.refs0].molecule_id.tolist()  # class1_refs only: read with fold 0's model
    for k in range(FOLDS):
        read_ids = ab.molecule_id[ab.fold == k].tolist() + (extra if k == 0 else [])
        (OUT / f"fold{k}_ids.txt").write_text(
            f"# gap-crossfit: the molecules fold {k}'s model reads (rankers/gap_crossfit/crossfit.py prep)\n" + "\n".join(sorted(read_ids)) + "\n")
    Q.log(f"{len(ab)} would-be A and B dev molecules in {FOLDS} folds; {len(extra)} would-be-3 molecules with references read by fold 0")

    inputs = Q.bundle_inputs()
    allowed, forbidden = ids(inputs["train_ids"]), ids(inputs["exclude_ids"])
    frames = {"t2_plain": _training_frame(inputs, allowed, forbidden, meta["top"]),
              "t2_regrouped": _training_frame(inputs, allowed, forbidden, meta["top"], True)}
    plain = joined(t1_inputs("ordinary"))
    frames["t1_plain"] = plain[plain.molecule_id.isin(set(ab.molecule_id))].reset_index(drop=True)
    del plain
    regrouped = joined(t1_inputs("resampled"))
    frames["t1_regrouped"] = regrouped[regrouped.molecule_id.isin(set(ab.molecule_id[ab.would_be == "B"]))].reset_index(drop=True)
    for name in ("t1_plain", "t1_regrouped"):
        f = frames[name]
        if not pd.api.types.is_bool_dtype(f.is_answer) or f.is_answer.isna().any() or (f.position > meta["top"]).any():
            raise SystemExit(f"{name}: labels or positions outside the model's scope")
        if np.isinf(f[features].to_numpy(np.float64)).any():
            raise SystemExit(f"{name}: infinite feature values")
    if set(frames["t1_regrouped"].condition) != {"class2"}:
        raise SystemExit("the tier-1 regrouped lists are class2 only")
    t2_ids = set(frames["t2_plain"].molecule_id) | allowed
    collisions = sorted((set(m.molecule_id)) & t2_ids)
    if collisions:
        raise SystemExit(f"{len(collisions)} tier-1 molecule ids collide with tier-2 ids, e.g. {collisions[:3]}")
    t2_keys = pd.read_parquet(Q.INPUT / "build/benchmark/tier2_answers.parquet", columns=["molecule_id", "molecule_key"])
    t2_keys = set(t2_keys.molecule_key[t2_keys.molecule_id.astype(str).isin(set(frames["t2_plain"].molecule_id))].astype(str))
    shared = ab[ab.molecule_key.astype(str).isin(t2_keys)]
    checks = {
        "tier1_tier2_id_collisions": 0,
        "tier1_frames_infinite_values": 0,
        "tier1_molecules_with_plain_rows": int(frames["t1_plain"].molecule_id.nunique()),
        "tier1_molecules_with_regrouped_rows": int(frames["t1_regrouped"].molecule_id.nunique()),
        "tier1_plain_conditions": frames["t1_plain"].condition.value_counts().to_dict(),
        "duplicate_molecule_keys_among_the_609": int(ab.molecule_key.duplicated().sum()),
        "dev_molecules_sharing_molecule_key_with_tier2_training": {
            "n": int(len(shared)), "by_would_be": shared.would_be.value_counts().to_dict(), "refs0": int(shared.refs0.sum()),
            "by_fold": {str(k): int((shared.fold == k).sum()) for k in range(FOLDS)},
            "note": "these structures are in both arms' tier-2 rows, so the comparison stays paired"},
        "training_values_against_reader_tables": {"ordinary": parity(frames["t1_plain"], "ordinary", features),
                                                  "resampled": parity(frames["t1_regrouped"], "resampled", features)},
    }
    for name, f in frames.items():
        f[cols].to_parquet(OUT / "frames" / f"{name}.parquet", index=False)
    doc = {"what": "gap-crossfit folds (rankers/gap_crossfit/crossfit.py prep)", "folds": FOLDS, "seed": SEED,
           "stratified_by": "would_be and refs == '0' (sklearn StratifiedKFold, shuffle, over the sorted molecule ids)",
           "strata_per_fold": {str(k): {s: int(((ab.fold == k) & (strata == s)).sum()) for s in sorted(set(strata))} for k in range(FOLDS)},
           "would_be_3_with_references_read_by_fold_0": sorted(extra),
           "rows": {name: int(len(f)) for name, f in frames.items()},
           "molecules": {name: int(f.molecule_id.nunique()) for name, f in frames.items()},
           "checks": checks, "fold": dict(zip(ab.molecule_id, (int(k) for k in ab.fold))), "seconds": round(time.time() - t0, 1)}
    atomic_json(OUT / "folds.json", doc)
    print(json.dumps({k: v for k, v in doc.items() if k != "fold"}, indent=1), flush=True)


def fold(a) -> None:
    import xgboost as xgb
    import benchmark.merge_rerank as mr
    from labtools.artifacts import atomic_json
    from labtools.evaluate import evaluate, ids_file
    from labtools.stages.stack_fit import FrameTier, legacy_settings
    from predict.rerank import TreeModel, export_xgb
    from rankers import regroup
    t0 = time.time()
    k = a.k
    out = OUT / f"fold{k}"
    out.mkdir(parents=True, exist_ok=False)
    meta, features = champion()
    folds = json.loads((OUT / "folds.json").read_text())["fold"]
    train = {m for m, f in folds.items() if f != k}
    read_ids = ids_file(OUT / f"fold{k}_ids.txt")
    if train & read_ids or not {m for m, f in folds.items() if f == k} <= read_ids:
        raise SystemExit("the fold's reading molecules overlap its training molecules")
    f = {name: pd.read_parquet(OUT / "frames" / f"{name}.parquet") for name in FRAMES}
    t1p = f["t1_plain"][f["t1_plain"].molecule_id.isin(train)]
    t1r = f["t1_regrouped"][f["t1_regrouped"].molecule_id.isin(train)]
    frame = pd.concat([f["t2_plain"], t1p], ignore_index=True)
    rframe = pd.concat([f["t2_regrouped"], t1r], ignore_index=True)
    if (set(frame.molecule_id) | set(rframe.molecule_id)) & read_ids:
        raise SystemExit("a molecule this fold reads has a row in its training frame")
    for x in (frame, rframe):
        if np.isinf(x[features].to_numpy(np.float64)).any():
            raise SystemExit("infinite training feature values")
    plain = FrameTier(frame, set(frame.molecule_id), features)
    retier = FrameTier(rframe, set(rframe.molecule_id), features)
    aug = regroup.Augmented(plain, retier, meta["retier_weight_share"])
    Q.log(f"fold {k}: {plain.n} plain rows of {len(plain.ids)} molecules ({len(t1p)} rows of {t1p.molecule_id.nunique()} tier-1), "
          f"{retier.n} regrouped rows of {len(retier.ids)} ({len(t1r)} rows of {t1r.molecule_id.nunique()} tier-1); {ROUNDS} rounds, {THREADS} threads")
    setting = meta["setting"]
    with legacy_settings(meta["max_rounds"], THREADS):  # as rankers/quickscreen.py fit with the rounds fixed
        tr = aug.trained
        params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED, **setting}
        weights = aug.weights(2.0)
        d, _ = mr.dmatrix(aug.matrix(features)[tr], aug.y[tr].astype(int), weights[tr], aug.group[tr], "rank:ndcg", features)
        fitted = mr.Fitted(xgb.train(params, d, ROUNDS), features)
    model = export_xgb(fitted.model, features, {
        "top": meta["top"], "table_tag": None, "rounds": ROUNDS, "setting": setting, "objective": "rank:ndcg", "weighting": "2:1",
        "variant": "A", "trained_on": f"tier 2 plus the tier-1 dev would-be A and B molecules outside fold {k} (rankers/gap_crossfit/crossfit.py)",
        "retier_train": "resample", "retier_weight_share": meta["retier_weight_share"], "max_rounds": meta["max_rounds"],
        "plain_validation": meta["plain_validation"]})
    matrix = aug.matrix(features)
    if not np.allclose(TreeModel(model).raw(matrix), fitted.raw(matrix), atol=1e-5, rtol=0):
        raise SystemExit("exported model differs from the fitted booster")
    atomic_json(out / "model.json", model)
    gain = fitted.model.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    queries = np.unique(aug.group[tr], return_index=True)[1]
    record = {"what": "gap-crossfit fit (rankers/gap_crossfit/crossfit.py fold)", "fold": k, "rounds": ROUNDS, "threads": THREADS,
              "features": len(features), "setting": setting, "retier_weight_share": meta["retier_weight_share"],
              "rows": {"tier2_plain": int(len(f["t2_plain"])), "tier1_plain": int(len(t1p)),
                       "tier2_regrouped": int(len(f["t2_regrouped"])), "tier1_regrouped": int(len(t1r)), "total": int(aug.n)},
              "molecules": {"tier2_plain": int(f["t2_plain"].molecule_id.nunique()), "tier1_plain": int(t1p.molecule_id.nunique()),
                            "tier2_regrouped": int(f["t2_regrouped"].molecule_id.nunique()), "tier1_regrouped": int(t1r.molecule_id.nunique())},
              "queries": int(len(queries)), "query_weight_values": sorted({round(float(w), 6) for w in weights[tr][queries]}),
              "molecules_read": len(read_ids), "read_molecules_in_training_rows": 0,
              "gain_share": {c: round(gain[c] / total, 5) for c in sorted(gain, key=gain.get, reverse=True)[:25]},
              "fit_seconds": round(time.time() - t0, 1)}
    atomic_json(out / "fit.json", record)
    Q.log(f"fold {k}: fitted in {record['fit_seconds']} s")
    del matrix, d, aug, plain, retier, frame, rframe, f
    base_tables = {v: Q.BASE / "tables" / f"{v}.parquet" for v in Q.VARIANTS}
    candidate = Q.spec(f"gap-crossfit-fold{k}", out / "model.json", base_tables)
    candidate["keep_ids"] = str(OUT / f"fold{k}_ids.txt")
    suite = json.loads((ROOT / "suites/dev-v2-top300.json").read_text())
    result = evaluate(candidate, Q.spec("quickscreen-base", Q.BASE / "model.json", base_tables), suite, out / "evaluation", input_root=Q.INPUT)
    if set(result["selection"]["molecule_ids"]) != read_ids:
        raise SystemExit("the evaluator read other molecules than the fold's")
    Q.log(f"fold {k}: read {len(read_ids)} molecules; done in {round(time.time() - t0, 1)} s")


def report(a) -> None:
    from labtools.artifacts import atomic_json, file_hash
    from rankers import realistic as R
    RESULTS.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "crossfit.json").exists():
        raise SystemExit("results/gap/crossfit/crossfit.json exists: completed evidence is not overwritten")
    folds_doc = json.loads((OUT / "folds.json").read_text())
    fold_of = folds_doc["fold"]
    refs = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    per = {g: [] for g in Q.GROUPS}
    fits, per_fold = {}, {}
    for k in range(FOLDS):
        result = json.loads((OUT / f"fold{k}/evaluation/result.json").read_text())
        fits[str(k)] = json.loads((OUT / f"fold{k}/fit.json").read_text())
        fits[str(k)]["model_sha256"] = file_hash(OUT / f"fold{k}/model.json")
        per_fold[str(k)] = {}
        for g in Q.GROUPS:
            pm = pd.DataFrame(result["per_molecule"][g])
            pm["fold"] = k
            per[g].append(pm)
            per_fold[str(k)][g] = {"n": int(len(pm)), "delta": round(float((pm.candidate_rr - pm.baseline_rr).mean()), 4)}
    doc = {"what": "gap-crossfit: cross-fitted candidate (tier 2 plus the other folds' tier-1 dev lists) minus the quick screen's base "
                   "(tier 2 only), each molecule read by the model of its own fold (rankers/gap_crossfit/crossfit.py report)",
           "base": str(Q.BASE), "base_model_sha256": file_hash(Q.BASE / "model.json"), "bootstrap": {"resamples": Q.BOOT, "seed": Q.SEED,
           "note": "paired, over molecules (rankers.quickscreen.boot_mean; the board deltas rankers.realistic.board_reading)"},
           "groups": {}, "test_like": {}, "per_fold_delta": per_fold}
    diffs, parts = {}, {}
    name_of = {"class1_refs": R.CLASS1, "class2_A": R.CLASS2A, "regrouped_kept": R.REGROUPED, "regrouped_resampled": R.REGROUPED_RESAMPLED}

    def row(pm: pd.DataFrame, d: np.ndarray) -> dict:
        return {"n": int(len(pm)), "base_mrr": round(float(pm.baseline_rr.mean()), 4), "candidate_mrr": round(float(pm.candidate_rr.mean()), 4),
                "delta": round(float(d.mean()), 4), "ci95": Q.boot_mean([(d, 1.0)]), "better": int((d > 0).sum()), "worse": int((d < 0).sum())}

    for g in Q.GROUPS:
        pm = pd.concat(per[g], ignore_index=True)
        pm["molecule_id"] = pm.molecule_id.astype(str)
        if pm.molecule_id.duplicated().any() or len(pm) != EXPECTED_N[g]:
            raise SystemExit(f"{g}: {len(pm)} molecules over the folds, duplicates {int(pm.molecule_id.duplicated().sum())}")
        if g != "class1_refs" and not (pm.molecule_id.map(fold_of) == pm.fold).all():
            raise SystemExit(f"{g}: a molecule was read by another fold's model")
        pm = pm.sort_values("molecule_id").reset_index(drop=True)  # the evaluator's order
        d = (pm.candidate_rr - pm.baseline_rr).to_numpy(np.float64)
        mol = pm.molecule_id.to_numpy()
        doc["groups"][g] = row(pm, d)
        if g in name_of:
            parts[name_of[g]] = (mol, d)
        if g != "class1_refs":
            zero = np.array([refs.get(m) == "0" for m in mol])
            diffs[g] = d[zero]
            doc["test_like"][g + "_refs0"] = row(pm[zero], d[zero])
        else:
            diffs[g] = d
    doc["expected_board"] = {term: R.board_reading(parts, regrouped=term) for term in ("kept", "resampled", "mean")}
    regrouped0 = (diffs["regrouped_kept"] + diffs["regrouped_resampled"]) / 2.0  # the same molecules in the same order
    doc["test_like"]["board"] = {
        "definition": f"{Q.P1} x class1_refs + {Q.P2A} x class2_A (refs 0) + {Q.P2B} x mean of the two regrouped tables (refs 0)",
        "delta": round(Q.P1 * float(diffs["class1_refs"].mean()) + Q.P2A * float(diffs["class2_A"].mean()) + Q.P2B * float(regrouped0.mean()), 4),
        "ci95": Q.boot_mean([(diffs["class1_refs"], Q.P1), (diffs["class2_A"], Q.P2A), (regrouped0, Q.P2B)])}
    null = json.loads((NULL / "screen.json").read_text())
    doc["null_control"] = {"path": str(NULL / "screen.json"), "sha256": file_hash(NULL / "screen.json"),
                           "what": "a random column fitted the same way at the same rounds: the screen's noise",
                           "groups": {g: {k: v[k] for k in ("n", "base_mrr", "delta", "ci95")} for g, v in null["groups"].items()},
                           "test_like": {g: {k: v[k] for k in ("delta", "ci95")} for g, v in null["test_like"].items()}}
    doc["base_mrr_equals_null_controls_base"] = {g: doc["groups"][g]["base_mrr"] == null["groups"][g]["base_mrr"] for g in Q.GROUPS}
    doc["folds"] = {k: v for k, v in folds_doc.items() if k != "fold"}
    doc["fits"] = fits
    atomic_json(RESULTS / "crossfit.json", doc)
    lines = ["| group | n | base | cross-fitted | delta [95 %] | better / worse | null control's delta |", "|---|---|---|---|---|---|---|"]
    for name, g in list(doc["groups"].items()) + list((k, v) for k, v in doc["test_like"].items() if k != "board"):
        n = (null["groups"] if name in null["groups"] else null["test_like"])[name]
        lines.append(f"| {name} | {g['n']} | {g['base_mrr']:.4f} | {g['candidate_mrr']:.4f} | {g['delta']:+.4f} [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] "
                     f"| {g['better']} / {g['worse']} | {n['delta']:+.4f} [{n['ci95'][0]:+.4f}, {n['ci95'][1]:+.4f}] |")
    mean, board, nboard = doc["expected_board"]["mean"], doc["test_like"]["board"], null["test_like"]["board"]
    lines += ["", "Expected board delta (headline groups, regrouped term the mean of the two tables): " +
              ", ".join(f"p2B {k}: {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in mean.items() if v),
              f"Test-like board delta ({board['definition']}): {board['delta']:+.4f} [{board['ci95'][0]:+.4f}, {board['ci95'][1]:+.4f}] "
              f"(null control: {nboard['delta']:+.4f} [{nboard['ci95'][0]:+.4f}, {nboard['ci95'][1]:+.4f}])",
              "", "Per fold (delta of each group's mean over the fold's molecules):", "",
              "| fold | " + " | ".join(Q.GROUPS) + " |", "|---|" + "---|" * len(Q.GROUPS)]
    for k in range(FOLDS):
        lines.append(f"| {k} | " + " | ".join(f"{per_fold[str(k)][g]['delta']:+.4f} (n {per_fold[str(k)][g]['n']})" for g in Q.GROUPS) + " |")
    (RESULTS / "screen.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def supplement(a) -> None:
    """Two facts read from the fit records (no fitting): the regrouped lists' share of the training weight in each
    arm, and the base arm's 25 largest gain shares beside the fold models' mean share of the same columns."""
    from labtools.artifacts import atomic_json
    if (RESULTS / "supplement.json").exists():
        raise SystemExit("results/gap/crossfit/supplement.json exists: completed evidence is not overwritten")
    meta, _ = champion()
    base = json.loads((Q.BASE / "fit.json").read_text())
    fits = [json.loads((OUT / f"fold{k}/fit.json").read_text()) for k in range(FOLDS)]
    from rankers.regroup import retier_weight
    w = retier_weight(meta["retier_weight_share"], 2.0)

    def shares(plain: int, regrouped: int) -> dict:
        return {"plain_molecules": plain, "regrouped_lists": regrouped,
                "regrouped_share_of_class2_weight": round(regrouped * w / (2.0 * plain + regrouped * w), 4),
                "regrouped_share_of_all_weight": round(regrouped * w / (3.0 * plain + regrouped * w), 4)}

    def seen(values: list) -> dict:
        if not values:
            return {"folds_recording": 0, "folds_mean": None, "folds_min": None, "folds_max": None}
        return {"folds_recording": len(values), "folds_mean": round(float(np.mean(values)), 5), "folds_min": min(values), "folds_max": max(values)}

    doc = {"what": "gap-crossfit supplement (rankers/gap_crossfit/crossfit.py supplement): read from the fit records, nothing fitted",
           "recorded_retier_weight_share": meta["retier_weight_share"], "regrouped_query_weight": round(w, 6),
           "query_weights_seen_in_fold_fits": sorted({x for f in fits for x in f["query_weight_values"]}),
           "weight": {"base": shares(base["training_molecules"], base["regrouped_molecules"]),
                      **{f"fold{f['fold']}": shares(f["molecules"]["tier2_plain"] + f["molecules"]["tier1_plain"],
                                                   f["molecules"]["tier2_regrouped"] + f["molecules"]["tier1_regrouped"]) for f in fits}},
           "note_weight": "each molecule's plain queries weigh 2 (class 2) + 4 x 0.25 (class-1 conditions); tier 2 has a regrouped list for 682 of "
                          "699 molecules, tier 1 only for would-be-B molecules, so the added rows lower the regrouped lists' share",
           "gain_share": {c: {"base": v, **seen([f["gain_share"][c] for f in fits if c in f["gain_share"]])} for c, v in base["gain_share"].items()},
           "note_gain_share": "each fit records its 25 largest shares; folds_*: over the fold models that record the column (folds_recording)",
           "gain_share_in_fold_top25_not_in_base_top25": {c: round(float(np.mean([f["gain_share"][c] for f in fits if c in f["gain_share"]])), 5)
                                                           for c in sorted({c for f in fits for c in f["gain_share"]} - set(base["gain_share"]))},
           "fit_seconds": [f["fit_seconds"] for f in fits]}
    atomic_json(RESULTS / "supplement.json", doc)
    print(json.dumps(doc, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("prep")
    f = sub.add_parser("fold")
    f.add_argument("k", type=int, choices=range(FOLDS))
    sub.add_parser("report")
    sub.add_parser("supplement")
    a = ap.parse_args()
    {"prep": prep, "fold": fold, "report": report, "supplement": supplement}[a.command](a)


if __name__ == "__main__":
    main()
