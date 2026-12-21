"""pc-calrefit: gap-crossfit2's cross-fit with the tier-1 class-1 and class-2 rows taken from the precursor-calibrated table.

Question (build/lab/task.md, the public-comparison round of 7 November 2026). The timsTOF precursor reads about +2 ppm
high on the dev and test spectra while the tier-2 training spectra sit at 0; a calibration by the library's curve per
adduct and m/z band (rerank_t1_top300_wcal, results/rankers/wcal/tables.json) recentres it but was null when read with
P's trees, which never saw calibrated rows. With the tier-1 training rows calibrated too, does the champion's recipe,
cross-fitted, read higher than the same recipe on uncalibrated rows (gap-crossfit2)?

Design (fixed by the brief; one candidate, no fallback): rankers/gap_crossfit2/crossfit2.py's recipe and folds
(gap-crossfit's prep, five folds, seed 0, Reweighted at the 0.2 share, 720 rounds, 8 threads, the champion's 92
features) with one change: the tier-1 plain frame's class1 and class2 rows of the 609 molecules are the calibrated
table's rows (build/merge/rerank_t1_top300_wcal.parquet joined with the four scorers' scores_t1_top300_wcal), for
training (the out-of-fold molecules) and for reading (each fold's molecules). The calibrated table has no class1_k1,
class1_k3 or class1_k10 lists, so those training rows stay the bundle's (uncalibrated); the regrouped tier-1 lists
(training) stay crossfit2's too (no calibrated regrouped tables exist). Reading: class1 and class2 only, with the
serving order (labtools.evaluate.score_frame, metric-key deduplication over the suite's keys layered with the wcal
keys), paired per molecule against crossfit2's own fold readings (its build directory, read only).

  python -I rankers/pc_calrefit/calrefit.py prep       # folds (= crossfit2's), frames, the reader's parity on crossfit2's models
  python -I rankers/pc_calrefit/calrefit.py weights    # every fold's query weights (= crossfit2's), nothing fitted
  python -I rankers/pc_calrefit/calrefit.py fold K     # fit fold K and read its molecules on the calibrated table
  python -I rankers/pc_calrefit/calrefit.py report     # results/pc/calrefit/calrefit.json and screen.md

Inputs are read from MASS_SPEC_INPUT_ROOT; outputs go to build/pc_calrefit and results/pc/calrefit only.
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
from rankers.gap_crossfit import crossfit as C  # noqa: E402
from rankers.gap_crossfit2 import crossfit2 as X  # noqa: E402

OUT = ROOT / "build/pc_calrefit"
RESULTS = ROOT / "results/pc/calrefit"
XB = Q.INPUT.parent / "mass-spec-gap-crossfit2/build/gap_crossfit2"  # crossfit2's build (another assignment's files; read only)
WCAL = Q.INPUT / "build/merge/rerank_t1_top300_wcal.parquet"
WCAL_KEYS = Q.INPUT / "build/rankers/wcal/candidate_metric_keys.parquet"
PLAIN = Q.INPUT / "build/merge/rerank_t1_top300.parquet"
CALIBRATED = ("class1", "class2")
READ_GROUPS = ("class1_refs", "class2_A", "class2_B")
BANDS = {"within 2 ppm": (0.0, 2.0), "2 to 5 ppm": (2.0, 5.0), "beyond 5 ppm": (5.0, np.inf),
         "within 5 ppm (the test spectra's range)": (0.0, 5.0)}  # the last overlaps the first two: no test spectrum lies beyond 5 ppm
C.OUT = OUT  # the reused functions read their modules' OUT
X.OUT = OUT


def suite() -> dict:
    return json.loads((ROOT / "suites/dev-v2-top300.json").read_text())


def keys() -> pd.Series:
    """candidate_key -> metric_key: the suite's file layered with the calibrated table's added keys (as rankers/window/read.py)."""
    s = suite()
    paths = [Q.INPUT / p for p in ([s["metric_keys"]] if isinstance(s["metric_keys"], str) else s["metric_keys"])] + [WCAL_KEYS]
    k = pd.concat([pd.read_parquet(p, columns=["candidate_key", "metric_key"]) for p in paths], ignore_index=True).drop_duplicates()
    if k.candidate_key.duplicated().any():
        raise SystemExit("a candidate key with two metric keys")
    return k.set_index("candidate_key")["metric_key"]


def wcal_table(ids: set) -> pd.DataFrame:
    """The calibrated table's class1 and class2 rows of these molecules joined with the four scorers' wcal scores."""
    df = pd.read_parquet(WCAL)
    for c in Q.KEY:
        df[c] = df[c].astype(str)
    df = df[df.molecule_id.isin(ids) & df.condition.isin(CALIBRATED)].reset_index(drop=True)
    for s in Q.SCORERS:
        t = pd.read_parquet(Q.INPUT / f"build/rankers/{s}/scores_t1_top300_wcal.parquet")
        for c in Q.KEY:
            t[c] = t[c].astype(str)
        if set(t.columns).difference(Q.KEY) & set(df.columns):
            raise SystemExit(f"{s}: score columns collide with the table")
        df = df.merge(t, on=Q.KEY, how="left", validate="one_to_one", indicator=True, sort=False)
        if (df["_merge"] != "both").any():
            raise SystemExit(f"{s}: wcal score rows missing")
        df = df.drop(columns="_merge")
    return df


def answer_mass_error(frame: pd.DataFrame, cond: str = "class2") -> dict:
    a = frame[frame.is_answer.astype(bool) & (frame.condition == cond)].mass_error_ppm.astype(float)
    return {"answers": int(len(a)), "median": round(float(a.median()), 3), "mean": round(float(a.mean()), 3),
            "abs_median": round(float(a.abs().median()), 3)}


def read_rows(df: pd.DataFrame, model_path: Path, mols: list[str], meta: pd.DataFrame) -> pd.DataFrame:
    """The answer's rank by this model over these molecules' class1 and class2 lists, as labtools.evaluate.evaluate reads
    a model export (score_frame with the model's own details, per_molecule per group). One row per group and molecule."""
    from labtools.evaluate import Inputs, model_details, score_frame
    from rankers.report import per_molecule
    spec = {"model": str(model_path)}
    details = model_details(spec, Inputs(ROOT))
    sub = df[df.molecule_id.isin(set(mols))].copy().reset_index(drop=True)
    ranks = score_frame(sub, spec, "ordinary", Inputs(ROOT), suite()["scope"], details)
    m = meta.loc[sorted(set(mols) & set(meta.index))]
    groups = {"class1_refs": ("class1", m.index[m.refs.astype(str) != "0"].tolist()),
              "class2_A": ("class2", m.index[m.would_be == "A"].tolist()),
              "class2_B": ("class2", m.index[m.would_be == "B"].tolist())}
    out = []
    for g, (cond, sel) in groups.items():
        mask = (sub.molecule_id.isin(sel) & (sub.condition == cond)).to_numpy()
        pm = per_molecule(sub[mask].reset_index(drop=True), {"candidate": ranks[mask]}, sel)
        pm["retrieved"] = sub[mask].groupby("molecule_id")["is_answer"].any().reindex(sel).fillna(False).astype(bool)
        pm["group"] = g
        out.append(pm.reset_index(names="molecule_id"))
    return pd.concat(out, ignore_index=True)


def metadata() -> pd.DataFrame:
    s = suite()
    m = pd.read_parquet(Q.INPUT / s["metadata"])
    m["molecule_id"] = m.molecule_id.astype(str)
    wb = pd.read_parquet(Q.INPUT / s["would_be"], columns=["molecule_id", "would_be"]).drop_duplicates()
    wb["molecule_id"] = wb.molecule_id.astype(str)
    return m.merge(wb, on="molecule_id", validate="one_to_one").set_index("molecule_id")


def crossfit2_rows(k: int) -> pd.DataFrame:
    r = json.loads((XB / f"fold{k}/evaluation/result.json").read_text())["per_molecule"]
    out = []
    for g in READ_GROUPS:
        pm = pd.DataFrame(r[g])
        pm["molecule_id"] = pm.molecule_id.astype(str)
        pm["group"] = g
        out.append(pm)
    return pd.concat(out, ignore_index=True)


def prep(a) -> None:
    from labtools.artifacts import atomic_json
    t0 = time.time()
    C.prep(a)  # gap-crossfit's population, folds, frames and checks, written under OUT
    mine = json.loads((OUT / "folds.json").read_text())
    theirs = json.loads((XB / "folds.json").read_text())
    first = json.loads((ROOT / "results/gap/crossfit/folds.json").read_text())
    same = {key: mine[key] == theirs[key] == first[key] for key in ("fold", "rows", "molecules", "strata_per_fold", "checks")}
    if not all(same.values()):
        raise SystemExit(f"the folds differ from crossfit2's: {same}")
    for k in range(C.FOLDS):
        if (OUT / f"fold{k}_ids.txt").read_text().split("\n", 1)[1] != (XB / f"fold{k}_ids.txt").read_text().split("\n", 1)[1]:
            raise SystemExit(f"fold {k}'s reading molecules differ from crossfit2's")
    Q.log("the folds, frames' row counts and checks equal crossfit2's (and gap-crossfit's committed folds.json); the reading ids equal its files")

    meta_, features = C.champion()
    cols = Q.KEY + ["position", "is_answer"] + features
    ab = set(mine["fold"])
    bundle = pd.read_parquet(OUT / "frames/t1_plain.parquet")
    (OUT / "frames/t1_plain.parquet").rename(OUT / "frames/t1_plain_bundle.parquet")
    cal = wcal_table(ab)
    if set(cal.molecule_id) != ab:
        raise SystemExit("the calibrated table does not cover the 609 molecules")
    if not pd.api.types.is_bool_dtype(cal.is_answer) or cal.is_answer.isna().any() or (cal.position > meta_["top"]).any():
        raise SystemExit("calibrated rows: labels or positions outside the model's scope")
    if np.isinf(cal[features].to_numpy(np.float64)).any():
        raise SystemExit("calibrated rows: infinite feature values")
    kept = bundle[~bundle.condition.isin(CALIBRATED)]
    frame = pd.concat([cal[cols], kept[cols]], ignore_index=True)
    frame = frame.sort_values(["molecule_id", "condition", "position"], kind="stable").reset_index(drop=True)
    frame.to_parquet(OUT / "frames/t1_plain.parquet", index=False)
    lists = frame.groupby(["condition", "molecule_id"]).is_answer.any()
    t2 = pd.read_parquet(OUT / "frames/t2_plain.parquet", columns=["condition", "is_answer", "mass_error_ppm"])

    # the reader's parity: crossfit2's fold models over the uncalibrated reading table must reproduce its own fold readings
    k_ = keys()
    m = metadata()
    plain = pd.read_parquet(PLAIN)
    for c in Q.KEY:
        plain[c] = plain[c].astype(str)
    from labtools.evaluate import ids_file, join_features
    every = set().union(*(ids_file(OUT / f"fold{k}_ids.txt") for k in range(C.FOLDS)))
    plain = plain[plain.molecule_id.isin(every) & plain.condition.isin(CALIBRATED)].reset_index(drop=True)
    plain["_metric_key"] = plain.candidate_key.map(k_)
    plain = join_features(plain, Q.BASE / "tables/ordinary.parquet")
    parity = {}
    for k in range(C.FOLDS):
        mine_rows = read_rows(plain, XB / f"fold{k}/model.json", sorted(ids_file(OUT / f"fold{k}_ids.txt")), m)
        ref = crossfit2_rows(k)
        j = mine_rows.merge(ref, on=["group", "molecule_id"], how="outer", suffixes=("_mine", "_xb"), indicator=True)
        parity[str(k)] = {"rows": int(len(j)), "unpaired": int((j["_merge"] != "both").sum()),
                          "rank_mismatches": int((j.candidate_rank_mine != j.candidate_rank_xb).sum())}
        if parity[str(k)]["unpaired"] or parity[str(k)]["rank_mismatches"]:
            raise SystemExit(f"fold {k}: this reader does not reproduce crossfit2's fold reading: {parity[str(k)]}")
    Q.log(f"reader parity on crossfit2's models: {parity}")
    del plain

    # the calibrated reading table: the class1 and class2 rows of every molecule the folds read
    read = wcal_table(every)
    read["_metric_key"] = read.candidate_key.map(k_)
    if read._metric_key.isna().any():
        raise SystemExit("calibrated rows without a metric key")
    read.to_parquet(OUT / "read_wcal.parquet", index=False)
    doc = {"what": "pc-calrefit prep (rankers/pc_calrefit/calrefit.py prep)",
           "folds_equal_crossfit2": True, "fold_ids_equal_crossfit2": True,
           "t1_plain_rows": {"calibrated_class1_class2": int(len(cal)), "bundle_class1_k_kept": int(len(kept)),
                             "bundle_class1_class2_replaced": int(bundle.condition.isin(CALIBRATED).sum()), "total": int(len(frame))},
           "t1_plain_conditions": frame.condition.value_counts().to_dict(),
           "lists_with_answer": {c: int(v) for c, v in lists.groupby(level=0).sum().items()},
           "lists": {c: int(v) for c, v in lists.groupby(level=0).size().items()},
           "answer_mass_error_ppm_class2": {"tier2_frame": answer_mass_error(t2), "tier1_bundle": answer_mass_error(bundle),
                                            "tier1_calibrated": answer_mass_error(frame)},
           "answer_mass_error_ppm_class1_k1_kept": answer_mass_error(frame, "class1_k1"),
           "reader_parity_on_crossfit2_models": parity,
           "reading_table": {"rows": int(len(read)), "molecules": int(read.molecule_id.nunique()),
                             "fold_molecules_absent": sorted(every - set(read.molecule_id))},
           "metric_keys": [suite()["metric_keys"], str(WCAL_KEYS.relative_to(Q.INPUT))],
           "seconds": round(time.time() - t0, 1)}
    atomic_json(OUT / "prep.json", doc)
    print(json.dumps(doc, indent=1), flush=True)


def weights(a) -> None:
    X.weights(a)  # every fold's Reweighted record over this experiment's frames -> OUT/weights_check.json
    mine, theirs = json.loads((OUT / "weights_check.json").read_text()), json.loads((XB / "weights_check.json").read_text())
    if mine != theirs:
        raise SystemExit(f"the query weights differ from crossfit2's:\n{mine}\n{theirs}")
    Q.log("every fold's query weights and shares equal crossfit2's")


def fold(a) -> None:
    import xgboost as xgb
    import benchmark.merge_rerank as mr
    from labtools.artifacts import atomic_json
    from labtools.evaluate import ids_file
    from labtools.stages.stack_fit import legacy_settings
    from predict.rerank import TreeModel, export_xgb
    t0 = time.time()
    k = a.k
    out = OUT / f"fold{k}"
    out.mkdir(parents=True, exist_ok=False)
    meta, features = C.champion()
    folds = json.loads((OUT / "folds.json").read_text())["fold"]
    train = {m for m, f in folds.items() if f != k}
    read_ids = ids_file(OUT / f"fold{k}_ids.txt")
    if train & read_ids or not {m for m, f in folds.items() if f == k} <= read_ids:
        raise SystemExit("the fold's reading molecules overlap its training molecules")
    aug = X.augmented(k)  # crossfit2's own training rows over this experiment's frames (t1_plain: calibrated class1 and class2)
    if (set(aug.plain.ids) | set(aug.retier.ids)) & read_ids:
        raise SystemExit("a molecule this fold reads has a row in its training frame")
    check = json.loads((OUT / "weights_check.json").read_text())[str(k)]
    Q.log(f"fold {k}: {aug.plain.n} plain rows of {len(aug.plain.ids)} molecules, {aug.retier.n} regrouped rows of {len(aug.retier.ids)}; "
          f"{C.ROUNDS} rounds, {C.THREADS} threads")
    setting = meta["setting"]
    with legacy_settings(meta["max_rounds"], C.THREADS):  # as gap-crossfit's fold
        tr = aug.trained
        params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED, **setting}
        w = aug.weights(2.0)
        d, _ = mr.dmatrix(aug.matrix(features)[tr], aug.y[tr].astype(int), w[tr], aug.group[tr], "rank:ndcg", features)
        fitted = mr.Fitted(xgb.train(params, d, C.ROUNDS), features)
    if X.LAST != check:
        raise SystemExit(f"fold {k}: the fit's weight record {X.LAST} differs from the check's {check}")
    model = export_xgb(fitted.model, features, {
        "top": meta["top"], "table_tag": None, "rounds": C.ROUNDS, "setting": setting, "objective": "rank:ndcg", "weighting": "2:1",
        "variant": "A", "trained_on": f"tier 2 plus the tier-1 dev would-be A and B molecules outside fold {k}, their class1 and class2 rows "
        "precursor-calibrated (rankers/pc_calrefit/calrefit.py)",
        "retier_train": "resample", "retier_weight_share": meta["retier_weight_share"], "max_rounds": meta["max_rounds"],
        "plain_validation": meta["plain_validation"]})
    matrix = aug.matrix(features)
    if not np.allclose(TreeModel(model).raw(matrix), fitted.raw(matrix), atol=1e-5, rtol=0):
        raise SystemExit("exported model differs from the fitted booster")
    atomic_json(out / "model.json", model)
    gain = fitted.model.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    queries = np.unique(aug.group[tr], return_index=True)[1]
    xfit = json.loads((XB / f"fold{k}/fit.json").read_text())
    record = {"what": "pc-calrefit fit (rankers/pc_calrefit/calrefit.py fold)", "fold": k, "rounds": C.ROUNDS, "threads": C.THREADS,
              "features": len(features), "setting": setting, "retier_weight_share": meta["retier_weight_share"],
              "rows": {"plain": int(aug.plain.n), "regrouped": int(aug.retier.n), "total": int(aug.n)},
              "crossfit2_rows": xfit["rows"], "queries": int(len(queries)),
              "query_weight_values": sorted({round(float(x), 6) for x in w[tr][queries]}),
              "molecules_read": len(read_ids), "read_molecules_in_training_rows": 0, "weight": dict(X.LAST),
              "gain_share": {c: round(gain[c] / total, 5) for c in sorted(gain, key=gain.get, reverse=True)},
              "fit_seconds": round(time.time() - t0, 1)}
    if record["queries"] != xfit["queries"] or record["query_weight_values"] != xfit["query_weight_values"]:
        raise SystemExit(f"fold {k}: queries or query weights differ from crossfit2's fit ({xfit['queries']}, {xfit['query_weight_values']})")
    atomic_json(out / "fit.json", record)
    Q.log(f"fold {k}: fitted in {record['fit_seconds']} s; mass_error_ppm gain share {record['gain_share'].get('mass_error_ppm')}")
    del matrix, d, aug
    table = pd.read_parquet(OUT / "read_wcal.parquet")
    rows = read_rows(table, out / "model.json", sorted(read_ids & set(table.molecule_id)), metadata())  # molecules the calibrated table holds
    rows["fold"] = k
    rows.to_csv(out / "per_molecule.csv", index=False)
    Q.log(f"fold {k}: read {rows.molecule_id.nunique()} molecules on the calibrated table; done in {round(time.time() - t0, 1)} s")


def splits(model_path: Path, feature: str) -> dict:
    doc = json.loads(model_path.read_text())
    i = doc["features"].index(feature)
    n = sum(sum(1 for f, l in zip(t["feature"], t["left"]) if l != -1 and f == i) for t in doc["trees"])
    total = sum(sum(1 for l in t["left"] if l != -1) for t in doc["trees"])
    return {"splits": int(n), "share_of_splits": round(n / total, 5)}


def report(a) -> None:
    from labtools.artifacts import atomic_json, file_hash
    RESULTS.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "calrefit.json").exists():
        raise SystemExit("results/pc/calrefit/calrefit.json exists: completed evidence is not overwritten")
    folds_doc = json.loads((OUT / "folds.json").read_text())
    fold_of = folds_doc["fold"]
    done = [k for k in range(C.FOLDS) if (OUT / f"fold{k}/per_molecule.csv").exists()]
    mine = pd.concat([pd.read_csv(OUT / f"fold{k}/per_molecule.csv", dtype={"molecule_id": str}) for k in done], ignore_index=True)
    theirs = pd.concat([crossfit2_rows(k).assign(fold=k) for k in done], ignore_index=True)
    j = mine.merge(theirs, on=["group", "molecule_id"], how="outer", suffixes=("", "_xb"), indicator=True)
    unpaired = j[j["_merge"] != "both"]
    j = j[j["_merge"] == "both"].copy()
    if (j.fold != j.fold_xb).any():
        raise SystemExit("a molecule read by different folds in the two arms")
    ab = j[j.group != "class1_refs"]
    if not (ab.molecule_id.map(fold_of) == ab.fold).all():
        raise SystemExit("a molecule was read by a model that trained on it")
    for k in done:
        tr = {m for m, f in fold_of.items() if f != k}
        if tr & set(j.molecule_id[j.fold == k]):
            raise SystemExit(f"fold {k}: a read molecule is among its training molecules")
    refs = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    j["refs0"] = j.molecule_id.map(refs) == "0"
    pc = pd.read_csv(ROOT / "results/public_compare/per_molecule.csv", dtype={"molecule_id": str}).set_index("molecule_id")
    j["ppm_consensus"] = j.molecule_id.map(pc.ppm_consensus)
    j["d"] = j.candidate_rr - j.candidate_rr_xb
    j = j.sort_values(["group", "molecule_id"]).reset_index(drop=True)

    def row(s: pd.DataFrame) -> dict:
        d = s.d.to_numpy(np.float64)
        if not len(d):
            return {"n": 0}
        return {"n": int(len(d)), "base_mrr": round(float(s.baseline_rr.mean()), 4), "crossfit2_mrr": round(float(s.candidate_rr_xb.mean()), 4),
                "calrefit_mrr": round(float(s.candidate_rr.mean()), 4), "delta": round(float(d.mean()), 4), "ci95": Q.boot_mean([(d, 1.0)]),
                "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                "recovered": int(((s.candidate_rank > 0) & (s.candidate_rank_xb == 0)).sum()),
                "lost": int(((s.candidate_rank == 0) & (s.candidate_rank_xb > 0)).sum()),
                "answer_in_table": {"crossfit2": int(s.retrieved_xb.sum()), "calrefit": int(s.retrieved.sum())}}

    doc = {"what": "pc-calrefit minus gap-crossfit2, per molecule, each molecule read by the model of its own fold in both arms "
                   "(rankers/pc_calrefit/calrefit.py report)",
           "folds_read": done, "folds_missing": [k for k in range(C.FOLDS) if k not in done],
           "bootstrap": {"resamples": Q.BOOT, "seed": Q.SEED, "note": "paired, over molecules (rankers.quickscreen.boot_mean)"},
           "unpaired": {"n": int(len(unpaired)), "by_side": unpaired["_merge"].astype(str).value_counts().to_dict(),
                        "molecules": sorted(unpaired.molecule_id.unique().tolist())},
           "groups": {}, "test_like": {}, "per_fold": {}, "by_consensus_ppm_band": {},
           "regrouped": "not read: no calibrated regrouped tables exist on this machine (the regrouped training lists are crossfit2's, uncalibrated)"}
    for g in READ_GROUPS:
        s = j[j.group == g]
        doc["groups"][g] = row(s)
        if g != "class1_refs":
            doc["test_like"][g + "_refs0"] = row(s[s.refs0])
        for k in done:
            doc["per_fold"].setdefault(str(k), {})[g] = row(s[s.fold == k]) | {"ci95": None}
        doc["by_consensus_ppm_band"][g] = {}
        for name, (lo, hi) in BANDS.items():
            b = s[(s.ppm_consensus.abs() >= lo) & (s.ppm_consensus.abs() < hi)]
            doc["by_consensus_ppm_band"][g][name] = row(b)
        doc["by_consensus_ppm_band"][g]["no consensus value"] = {"n": int(s.ppm_consensus.isna().sum())}
    c1, a_, a0 = (j[j.group == "class1_refs"].d.to_numpy(), j[j.group == "class2_A"].d.to_numpy(),
                  j[(j.group == "class2_A") & j.refs0].d.to_numpy())
    doc["partial_board"] = {
        "definition": f"{Q.P1} x class1_refs + {Q.P2A} x class2_A; the regrouped term (p2B x regrouped) is not read",
        "all": {"delta": round(Q.P1 * float(c1.mean()) + Q.P2A * float(a_.mean()), 4), "ci95": Q.boot_mean([(c1, Q.P1), (a_, Q.P2A)])},
        "test_like": {"delta": round(Q.P1 * float(c1.mean()) + Q.P2A * float(a0.mean()), 4), "ci95": Q.boot_mean([(c1, Q.P1), (a0, Q.P2A)])}}
    near = j.ppm_consensus.abs() < 5.0
    c1n, an = j[(j.group == "class1_refs") & near].d.to_numpy(), j[(j.group == "class2_A") & near].d.to_numpy()
    doc["partial_board"]["within_5_ppm"] = {"delta": round(Q.P1 * float(c1n.mean()) + Q.P2A * float(an.mean()), 4),
                                            "ci95": Q.boot_mean([(c1n, Q.P1), (an, Q.P2A)]), "n": [int(len(c1n)), int(len(an))]}
    fits = {str(k): json.loads((OUT / f"fold{k}/fit.json").read_text()) for k in done}
    xfits = {str(k): json.loads((XB / f"fold{k}/fit.json").read_text()) for k in done}

    def share(f: dict, c: str):
        return f["gain_share"].get(c)

    doc["mass_error_ppm"] = {
        "gain_share_calrefit": {k: share(f, "mass_error_ppm") for k, f in fits.items()},
        "gain_share_crossfit2": {k: share(f, "mass_error_ppm") for k, f in xfits.items()},
        "crossfit2_note": "crossfit2's fit records hold its 25 largest gain shares only; None: below its 25th share "
                          + str({k: min(f["gain_share"].values()) for k, f in xfits.items()}),
        "gain_share_base_arm": json.loads((Q.BASE / "fit.json").read_text())["gain_share"].get("mass_error_ppm"),
        "splits_calrefit": {k: splits(OUT / f"fold{k}/model.json", "mass_error_ppm") for k in fits},
        "splits_crossfit2": {k: splits(XB / f"fold{k}/model.json", "mass_error_ppm") for k in fits},
        "splits_base_arm": splits(Q.BASE / "model.json", "mass_error_ppm"),
        "answer_mass_error_ppm_class2": json.loads((OUT / "prep.json").read_text())["answer_mass_error_ppm_class2"]}
    top = ("s4_rank", "order_score", "analogue_rank", "pop_pmid", "ranker_score", "window_margin", "window_size", "ranker_z")
    doc["gain_share_named"] = {c: {"calrefit_folds_mean": round(float(np.mean([f["gain_share"].get(c, 0.0) for f in fits.values()])), 5),
                                   "crossfit2_folds": [f["gain_share"].get(c) for f in xfits.values()]} for c in top}
    doc["fits"] = {k: {key: f[key] for key in ("rows", "crossfit2_rows", "queries", "query_weight_values", "fit_seconds", "weight")}
                   | {"model_sha256": file_hash(OUT / f"fold{k}/model.json")} for k, f in fits.items()}
    doc["prep"] = json.loads((OUT / "prep.json").read_text())
    control = OUT / "control_fold0.json"  # rankers/pc_calrefit/control.py: this fit code over crossfit2's frames
    doc["procedure_check"] = json.loads(control.read_text()) if control.exists() else None
    doc["crossfit2_source"] = {"what": "gap-crossfit2's fold readings and fit records (its worktree's build, not committed), read only",
                               "files": {str(k): file_hash(XB / f"fold{k}/evaluation/result.json") for k in done}}
    doc["noise_floor"] = "a reseed moves a dev group by up to 0.017 and a refs-0 subset by up to 0.032 (results/gap/bag/README.md)"
    atomic_json(RESULTS / "calrefit.json", doc)
    j.drop(columns=["_merge"]).to_csv(OUT / "paired.csv", index=False)

    def cell(v: dict) -> str:
        return f"{v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" if v.get("n") else "n 0"

    lines = ["| group | n | base (tier 2 only) | crossfit2 | calrefit | calrefit − crossfit2 [95 %] | better / worse | recovered / lost |",
             "|---|---:|---:|---:|---:|---|---|---|"]
    for name, v in list(doc["groups"].items()) + list(doc["test_like"].items()):
        lines.append(f"| {name} | {v['n']} | {v['base_mrr']:.4f} | {v['crossfit2_mrr']:.4f} | {v['calrefit_mrr']:.4f} | {cell(v)} "
                     f"| {v['better']} / {v['worse']} | {v['recovered']} / {v['lost']} |")
    pb = doc["partial_board"]
    lines += ["", f"Partial board delta ({pb['definition']}): all {cell(pb['all'] | {'n': 1})}; test-like (class2_A refs 0) {cell(pb['test_like'] | {'n': 1})}; "
              f"within 5 ppm {cell(pb['within_5_ppm'])}",
              "", "Per fold (calrefit − crossfit2):", "", "| fold | " + " | ".join(READ_GROUPS) + " |", "|---|" + "---|" * len(READ_GROUPS)]
    for k, v in doc["per_fold"].items():
        lines.append(f"| {k} | " + " | ".join(f"{v[g]['delta']:+.4f} (n {v[g]['n']}, {v[g]['better']}/{v[g]['worse']})" for g in READ_GROUPS) + " |")
    lines += ["", "By the consensus precursor error |ppm_consensus| (results/public_compare/per_molecule.csv):", "",
              "| group | band | n | crossfit2 | calrefit | calrefit − crossfit2 [95 %] | better / worse |", "|---|---|---:|---:|---:|---|---|"]
    for g, bands in doc["by_consensus_ppm_band"].items():
        for name, v in bands.items():
            if v.get("n") and "delta" in v:
                lines.append(f"| {g} | {name} | {v['n']} | {v['crossfit2_mrr']:.4f} | {v['calrefit_mrr']:.4f} | {cell(v)} | {v['better']} / {v['worse']} |")
    me = doc["mass_error_ppm"]
    lines += ["", f"mass_error_ppm gain share per fold: calrefit {me['gain_share_calrefit']}; crossfit2 {me['gain_share_crossfit2']} "
              f"(None: below its 25th share); base arm {me['gain_share_base_arm']}",
              f"mass_error_ppm splits per fold: calrefit {me['splits_calrefit']}; crossfit2 {me['splits_crossfit2']}; base arm {me['splits_base_arm']}"]
    (RESULTS / "screen.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("prep")
    sub.add_parser("weights")
    f = sub.add_parser("fold")
    f.add_argument("k", type=int, choices=range(C.FOLDS))
    sub.add_parser("report")
    a = ap.parse_args()
    {"prep": prep, "weights": weights, "fold": fold, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
