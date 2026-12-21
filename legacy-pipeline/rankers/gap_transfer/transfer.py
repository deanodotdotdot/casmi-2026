"""gap-transfer: does training the trees on gnps timsTOF lists transfer to the Enveda natural products? (the gap
round, 6 November 2026)

Question. Do trees fitted on tier 2 plus the gnps-slice tier-1 dev lists read better on the Enveda natural-product
slice (np, and tb separately) than trees fitted on tier 2 alone? A transfer test without cross-fitting: no np or tb
molecule is in either arm's training rows. Both arms leave out GLACIER's seven columns (GLACIER saw most dev
molecules in training).

Design (fixed in build/lab/task.md before the run; one candidate, no tuning):
- base_ng: rankers/quickscreen.py fit --out build/quickscreen/base_ng --rounds 720 --drop glacier_* (tier 2 only);
- gnps_ng (`fit`): the same rows plus every gnps-slice dev molecule that is would-be A or B: all its rows of the
  bundle's tier-1 ordinary table appended to the plain rows, the would-be-B molecules' regrouped lists with resampled
  counts appended to the regrouped rows (the frames gap-crossfit builds, without folds), the recipe's weights, 720
  rounds, 8 threads, the champion's other 85 columns;
- `read`: rankers/quickscreen.py read refuses this molecule set (labtools.evaluate.evaluate raises "empty required
  group" because no np or tb molecule is would-be B), so the two models are read with labtools.evaluate.score_frame
  on the suite's ordinary table, exactly as evaluate does for class1_refs and class2_A (metric-key deduplication,
  rankers.report.per_molecule); the reader is checked against the quick screen's recorded ranks first;
- `report`: paired differences per slice, bootstrap over molecules (2,000 resamples, seed 0).

  python -I rankers/gap_transfer/transfer.py fit            # build/quickscreen/gnps_ng (model.json, fit.json, checks)
  python -I rankers/gap_transfer/transfer.py fit --check    # tier 2 only through this script: must equal base_ng's trees
  python -I rankers/gap_transfer/transfer.py read           # build/gap_transfer/read_np.json
  python -I rankers/gap_transfer/transfer.py report         # results/gap/transfer/transfer.json and screen_np.md

Inputs are read from MASS_SPEC_INPUT_ROOT; outputs go to build/quickscreen/gnps_ng, build/gap_transfer and
results/gap/transfer only.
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

OUT = ROOT / "build/gap_transfer"
BASE_NG = ROOT / "build/quickscreen/base_ng"
GNPS_NG = ROOT / "build/quickscreen/gnps_ng"
CHECK = OUT / "t2_check"
IDS = OUT / "np_tb_ids.txt"
RESULTS = ROOT / "results/gap/transfer"
ROUNDS, THREADS = 720, 8
GLACIER = ("glacier_cos", "glacier_cos_max", "glacier_cos_rank", "glacier_cos_gap", "glacier_cos_z", "glacier_n", "glacier_na_cos")
NULL = Q.INPUT / "build/quickscreen/null_random_r720"
CROSSFIT = ROOT / "results/gap/crossfit/crossfit.json"
READ_GROUPS = {"class1_refs": "class1", "class2_A": "class2"}


def population() -> pd.DataFrame:
    """Every tier-1 dev molecule (the final slice removed by id before anything is loaded for it) with slice, would_be,
    refs and molecule_key, sorted by id."""
    from rankers import realistic as R
    wb = pd.read_parquet(Q.INPUT / "build/merge/features_t1_AB.parquet", columns=["molecule_id", "would_be"]).drop_duplicates()
    meta = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "slice", "refs", "molecule_key"])
    for t in (wb, meta):
        t["molecule_id"] = t["molecule_id"].astype(str)
    m = wb.merge(meta, on="molecule_id", validate="one_to_one")
    m = m[R.dev_mask(m.molecule_id.to_numpy())].sort_values("molecule_id").reset_index(drop=True)
    m["refs0"] = m.refs.astype(str) == "0"
    return m


def fit(a) -> None:
    import xgboost as xgb
    import benchmark.merge_rerank as mr
    from labtools.artifacts import atomic_json, file_hash
    from labtools.stages.common import ids, joined
    from labtools.stages.stack_fit import FrameTier, _training_frame, legacy_settings
    from predict.rerank import TreeModel, export_xgb
    from rankers import realistic as R
    from rankers import regroup
    t0 = time.time()
    out = CHECK if a.check else GNPS_NG
    out.mkdir(parents=True, exist_ok=False)
    OUT.mkdir(parents=True, exist_ok=True)
    meta, champion_features = C.champion()
    features = [f for f in champion_features if f not in GLACIER]
    base_features = json.loads((BASE_NG / "model.json").read_text())["features"]
    if features != base_features or len(features) != 85:
        raise SystemExit("the feature list differs from base_ng's")
    cols = Q.KEY + ["position", "is_answer"] + features
    pop = population()
    gnps = pop[(pop.slice == "gnps") & pop.would_be.isin(["A", "B"])]
    held = pop[pop.slice.isin(["np", "tb"])]
    held_ids = set(held.molecule_id)
    counts = {"gnps_would_be": gnps.would_be.value_counts().to_dict(), "held_out_slices": held.slice.value_counts().to_dict(),
              "held_out_would_be": held.would_be.value_counts().to_dict(), "held_out_refs0": int(held.refs0.sum())}
    Q.log(f"population: {counts}")
    if not a.check and not IDS.exists():
        IDS.write_text("# gap-transfer: the dev molecules of the np and tb slices (rankers/gap_transfer/transfer.py fit)\n"
                       + "\n".join(sorted(held_ids)) + "\n")

    inputs = Q.bundle_inputs()
    allowed, forbidden = ids(inputs["train_ids"]), ids(inputs["exclude_ids"])
    t2p = _training_frame(inputs, allowed, forbidden, meta["top"])
    t2r = _training_frame(inputs, allowed, forbidden, meta["top"], True)
    if (set(t2p.molecule_id) | set(t2r.molecule_id) | allowed) & set(pop.molecule_id):
        raise SystemExit("a tier-1 dev molecule id among the tier-2 ids")
    checks = {"held_out_molecules_in_base_ng_training_rows": 0}  # the tier-2 frames are base_ng's training rows
    if a.check:
        t1p, t1r = t2p.iloc[:0], t2r.iloc[:0]
    else:
        plain = joined(C.t1_inputs("ordinary"))
        plain["molecule_id"] = plain.molecule_id.astype(str)
        t1p = plain[plain.molecule_id.isin(set(gnps.molecule_id))].reset_index(drop=True)
        del plain
        regrouped = joined(C.t1_inputs("resampled"))
        regrouped["molecule_id"] = regrouped.molecule_id.astype(str)
        t1r = regrouped[regrouped.molecule_id.isin(set(gnps.molecule_id[gnps.would_be == "B"]))].reset_index(drop=True)
        del regrouped
        for name, f in (("tier-1 plain", t1p), ("tier-1 regrouped", t1r)):
            if not pd.api.types.is_bool_dtype(f.is_answer) or f.is_answer.isna().any() or (f.position > meta["top"]).any():
                raise SystemExit(f"{name}: labels or positions outside the model's scope")
            if not R.dev_mask(f.molecule_id.unique()).all():
                raise SystemExit(f"{name}: a final-slice molecule")
        if set(t1r.condition) != {"class2"}:
            raise SystemExit("the tier-1 regrouped lists are class2 only")
        if set(t1p.molecule_id) != set(gnps.molecule_id):
            raise SystemExit("a gnps would-be A or B dev molecule has no row in the tier-1 ordinary table")
    frame = pd.concat([t2p[cols], t1p[cols]], ignore_index=True)
    rframe = pd.concat([t2r[cols], t1r[cols]], ignore_index=True)
    in_training = (set(frame.molecule_id) | set(rframe.molecule_id)) & held_ids
    if in_training:
        raise SystemExit(f"{len(in_training)} np or tb molecules have a row in the training frame")
    checks["held_out_molecules_in_gnps_ng_training_rows"] = 0
    for x in (frame, rframe):
        if np.isinf(x[features].to_numpy(np.float64)).any():
            raise SystemExit("infinite training feature values")
    # structures: a held-out molecule whose answer is also the answer of a training molecule (other spectra, same key)
    t2_keys = pd.read_parquet(Q.INPUT / "build/benchmark/tier2_answers.parquet", columns=["molecule_id", "molecule_key"])
    t2_keys = set(t2_keys.molecule_key[t2_keys.molecule_id.astype(str).isin(set(t2p.molecule_id))].astype(str))
    gnps_keys = set(gnps.molecule_key.astype(str))
    held_key = held.molecule_key.astype(str)
    checks["held_out_sharing_molecule_key_with_tier2_training"] = {
        "ids": sorted(held.molecule_id[held_key.isin(t2_keys)]), "note": "in both arms' training rows, so the comparison stays paired"}
    checks["held_out_sharing_molecule_key_with_added_gnps_molecules"] = {
        "ids": sorted(held.molecule_id[held_key.isin(gnps_keys)]),
        "note": "the candidate trained on another spectrum set of the same answer; the report also reads without them"}
    plain_t, retier_t = FrameTier(frame, set(frame.molecule_id), features), FrameTier(rframe, set(rframe.molecule_id), features)
    aug = regroup.Augmented(plain_t, retier_t, meta["retier_weight_share"])
    Q.log(f"{plain_t.n} plain rows of {len(plain_t.ids)} molecules ({len(t1p)} rows of {t1p.molecule_id.nunique()} tier-1), "
          f"{retier_t.n} regrouped rows of {len(retier_t.ids)} ({len(t1r)} rows of {t1r.molecule_id.nunique()} tier-1); "
          f"{len(features)} features, {ROUNDS} rounds, {THREADS} threads")
    setting = meta["setting"]
    with legacy_settings(meta["max_rounds"], THREADS):  # as rankers/quickscreen.py fit with the rounds fixed
        tr = aug.trained
        params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED, **setting}
        weights = aug.weights(2.0)
        d, _ = mr.dmatrix(aug.matrix(features)[tr], aug.y[tr].astype(int), weights[tr], aug.group[tr], "rank:ndcg", features)
        fitted = mr.Fitted(xgb.train(params, d, ROUNDS), features)
    model = export_xgb(fitted.model, features, {
        "top": meta["top"], "table_tag": None, "rounds": ROUNDS, "setting": setting, "objective": "rank:ndcg", "weighting": "2:1",
        "variant": "A", "trained_on": ("tier 2 (the check of rankers/gap_transfer/transfer.py against quickscreen fit)" if a.check else
                                       "tier 2 plus the gnps-slice tier-1 dev would-be A and B molecules (rankers/gap_transfer/transfer.py)"),
        "retier_train": "resample", "retier_weight_share": meta["retier_weight_share"], "max_rounds": meta["max_rounds"],
        "plain_validation": meta["plain_validation"]})
    matrix = aug.matrix(features)
    if not np.allclose(TreeModel(model).raw(matrix), fitted.raw(matrix), atol=1e-5, rtol=0):
        raise SystemExit("exported model differs from the fitted booster")
    atomic_json(out / "model.json", model)
    if a.check:
        base = json.loads((BASE_NG / "model.json").read_text())
        same = base["trees"] == json.loads((out / "model.json").read_text())["trees"]
        atomic_json(out / "check.json", {"what": "tier 2 only, fitted through rankers/gap_transfer/transfer.py fit --check, against "
                                                 "build/quickscreen/base_ng (rankers/quickscreen.py fit)", "trees_identical": bool(same),
                                         "n_trees": len(base["trees"]), "base_ng_model_sha256": file_hash(BASE_NG / "model.json"),
                                         "seconds": round(time.time() - t0, 1)})
        Q.log(f"check: trees identical to base_ng's: {same}")
        if not same:
            raise SystemExit("this script's fit differs from rankers/quickscreen.py fit on the same rows")
        return
    gain = fitted.model.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    queries = np.unique(aug.group[tr], return_index=True)[1]
    w = regroup.retier_weight(meta["retier_weight_share"], 2.0)

    def share(plain_n: int, regrouped_n: int) -> float:
        return round(regrouped_n * w / (2.0 * plain_n + regrouped_n * w), 4)

    record = {"what": "gap-transfer fit (rankers/gap_transfer/transfer.py fit): tier 2 plus the gnps-slice dev would-be A and B lists",
              "features": features, "new_columns": [], "dropped": sorted(GLACIER), "rounds": ROUNDS, "rounds_fixed": True,
              "threads": THREADS, "seed": 0, "setting": setting, "retier_weight_share": meta["retier_weight_share"],
              "population": counts,
              "rows": {"tier2_plain": int(len(t2p)), "tier1_plain": int(len(t1p)), "tier2_regrouped": int(len(t2r)),
                       "tier1_regrouped": int(len(t1r)), "total": int(aug.n)},
              "molecules": {"tier2_plain": int(t2p.molecule_id.nunique()), "tier1_plain": int(t1p.molecule_id.nunique()),
                            "tier2_regrouped": int(t2r.molecule_id.nunique()), "tier1_regrouped": int(t1r.molecule_id.nunique())},
              "tier1_plain_conditions": t1p.condition.value_counts().to_dict(),
              "queries": int(len(queries)), "query_weight_values": sorted({round(float(x), 6) for x in weights[tr][queries]}),
              "regrouped_share_of_class2_weight": {"base_ng": share(t2p.molecule_id.nunique(), t2r.molecule_id.nunique()),
                                                   "gnps_ng": share(len(plain_t.ids), len(retier_t.ids))},
              "checks": checks, "held_out_ids_file": {"path": str(IDS), "sha256": file_hash(IDS), "n": len(held_ids)},
              "gain_share": {c: round(gain[c] / total, 5) for c in sorted(gain, key=gain.get, reverse=True)[:25]},
              "bundle": str(Q.BUNDLE), "model_sha256": file_hash(out / "model.json"), "seconds": round(time.time() - t0, 1)}
    atomic_json(out / "fit.json", record)
    Q.log(f"fitted in {record['seconds']} s -> {out / 'model.json'}; checks: "
          f"{ {k: (len(v['ids']) if isinstance(v, dict) else v) for k, v in checks.items()} }")


def read(a) -> None:
    """class1_refs and class2_A of the np and tb dev molecules, both arms, as labtools.evaluate.evaluate reads them."""
    import pyarrow.parquet as pq
    from labtools.artifacts import atomic_json, file_hash, read_json
    from labtools.evaluate import Inputs, ids_file, metric_keys, score_frame
    from rankers.report import per_molecule
    t0 = time.time()
    target = OUT / "read_np.json"
    if target.exists():
        raise SystemExit(f"{target} exists: completed evidence is not overwritten")
    inputs = Inputs(str(Q.INPUT))
    suite = read_json(ROOT / "suites/dev-v2-top300.json")
    keep = ids_file(IDS)
    frozen = read_json(inputs.path(suite["frozen"]))["molecules"]
    ids = sorted((set(frozen) - ids_file(inputs.path(suite["exclude"]))) & keep)  # the evaluator's selection
    if set(ids) != keep:
        raise SystemExit("an np or tb id is outside the suite's dev selection")
    metadata = pd.read_parquet(inputs.path(suite["metadata"]))
    metadata["molecule_id"] = metadata["molecule_id"].astype(str)
    wb = pd.read_parquet(inputs.path(suite["would_be"]), columns=["molecule_id", "would_be"]).drop_duplicates()
    wb["molecule_id"] = wb["molecule_id"].astype(str)
    metadata = metadata.merge(wb, on="molecule_id", validate="one_to_one").set_index("molecule_id").loc[ids]
    if set(metadata["slice"]) - {"np", "tb"}:
        raise SystemExit("a molecule outside the np and tb slices")
    selected = {"class1_refs": metadata.index[metadata["refs"].astype(str) != "0"].tolist(),
                "class2_A": metadata.index[metadata["would_be"] == "A"].tolist()}
    empty = sorted(g for g, n in {"class2_B": int((metadata["would_be"] == "B").sum())}.items() if n == 0)
    keys = metric_keys(suite, inputs)
    df = pq.read_table(inputs.path(suite["tables"]["ordinary"]),
                       filters=[("molecule_id", "in", ids), ("condition", "in", ["class1", "class2"])]).to_pandas()
    df["molecule_id"] = df["molecule_id"].astype(str)
    df = df.reset_index(drop=True)
    if not df["candidate_key"].isin(keys.index).all() or df.duplicated(Q.KEY).any():
        raise SystemExit("candidate missing from the metric-key mapping, or duplicate keys")
    df["_metric_key"] = df["candidate_key"].map(keys)
    tables = Q.joined_tables(OUT, {}, set(ids), "tables_np")  # the tool's join of the four scorers' columns
    arms = {"candidate": GNPS_NG / "model.json", "baseline": BASE_NG / "model.json", "recorded": Q.BASE / "model.json"}
    ranks = {label: score_frame(df, Q.spec(label, path, tables, str(IDS)), "ordinary", inputs, suite["scope"]) for label, path in arms.items()}
    # the reader against the quick screen's record: the champion-recipe base model (with GLACIER) on the GLACIER-clean
    # np and tb molecules, whose ranks the null control's evaluation recorded as its baseline
    recorded = read_json(NULL / "evaluation/result.json")
    if Path(recorded["baseline"]["model"]).resolve() != (Q.BASE / "model.json").resolve():
        raise SystemExit("the null control's baseline is not the quick screen's base model")
    doc = {"what": "gap-transfer read (rankers/gap_transfer/transfer.py read): gnps_ng (candidate) and base_ng (baseline) on the np and tb "
                   "dev molecules, labtools.evaluate.score_frame on the suite's ordinary table",
           "why_not_quickscreen_read": f"labtools.evaluate.evaluate raises 'empty required group' for {empty}: no np or tb molecule is would-be B "
                                       "(read from the code, labtools/evaluate.py; the tool was not run on this set)",
           "models": {k: {"path": str(p), "sha256": file_hash(p)} for k, p in arms.items()},
           "keep_ids": {"path": str(IDS), "sha256": file_hash(IDS), "n": len(ids)}, "rank_check": {}, "per_molecule": {}}
    for g, cond in READ_GROUPS.items():
        mask = (df["molecule_id"].isin(selected[g]) & (df["condition"] == cond)).to_numpy()
        sub = df[mask].copy().reset_index(drop=True)
        pm = per_molecule(sub, {label: values[mask] for label, values in ranks.items()}, selected[g])
        pm["retrieved"] = sub.groupby("molecule_id")["is_answer"].any().reindex(selected[g]).fillna(False).astype(bool)
        pm["slice"] = metadata.loc[selected[g], "slice"].to_numpy()
        rec = pd.DataFrame(recorded["per_molecule"][g]).set_index("molecule_id")
        both = [m for m in selected[g] if m in rec.index]
        agree = bool((pm.loc[both, "recorded_rank"].to_numpy() == rec.loc[both, "baseline_rank"].to_numpy()).all()
                     and (pm.loc[both, "retrieved"].to_numpy() == rec.loc[both, "retrieved"].to_numpy()).all())
        doc["rank_check"][g] = {"molecules_compared": len(both), "ranks_and_retrieved_agree": agree}
        if not agree or not both:
            raise SystemExit(f"{g}: this reader's ranks differ from the quick screen's record: {doc['rank_check'][g]}")
        doc["per_molecule"][g] = pm.drop(columns=["recorded_rank", "recorded_rr"]).reset_index(names="molecule_id").to_dict("records")
    doc["inputs"] = dict(sorted(inputs.identities.items()))
    doc["seconds"] = round(time.time() - t0, 1)
    atomic_json(target, doc)
    Q.log(f"read {len(ids)} molecules in {doc['seconds']} s; rank check {doc['rank_check']} -> {target}")


def report(a) -> None:
    import subprocess
    from labtools.artifacts import atomic_json, file_hash
    RESULTS.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "transfer.json").exists():
        raise SystemExit("results/gap/transfer/transfer.json exists: completed evidence is not overwritten")
    rd = json.loads((OUT / "read_np.json").read_text())
    fit_doc = json.loads((GNPS_NG / "fit.json").read_text())
    base_fit = json.loads((BASE_NG / "fit.json").read_text())
    check = json.loads((CHECK / "check.json").read_text()) if (CHECK / "check.json").exists() else None
    shared = set(fit_doc["checks"]["held_out_sharing_molecule_key_with_added_gnps_molecules"]["ids"])

    def row(pm: pd.DataFrame) -> dict | None:
        if not len(pm):
            return None
        d = (pm.candidate_rr - pm.baseline_rr).to_numpy(np.float64)
        return {"n": int(len(pm)), "base_mrr": round(float(pm.baseline_rr.mean()), 4), "candidate_mrr": round(float(pm.candidate_rr.mean()), 4),
                "delta": round(float(d.mean()), 4), "ci95": Q.boot_mean([(d, 1.0)]), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                "base_rank1": int((pm.baseline_rank == 1).sum()), "candidate_rank1": int((pm.candidate_rank == 1).sum()),
                "retrieval_recall": round(float(pm.retrieved.mean()), 4)}

    doc = {"what": "gap-transfer: gnps_ng (tier 2 plus the gnps-slice dev would-be A and B lists) minus base_ng (tier 2 only), both without "
                   "GLACIER's columns, read on the np and tb dev molecules, none of which is in either arm's training rows "
                   "(rankers/gap_transfer/transfer.py report)",
           "bootstrap": {"resamples": Q.BOOT, "seed": Q.SEED, "note": "paired, over molecules (rankers.quickscreen.boot_mean)"},
           "readings": {}, "without_structures_among_the_added_gnps_molecules": {"molecules_removed": sorted(shared), "readings": {}}}
    for g in READ_GROUPS:
        pm = pd.DataFrame(rd["per_molecule"][g]).sort_values("molecule_id").reset_index(drop=True)
        for s in ("np", "tb"):
            doc["readings"][f"{g}_{s}"] = row(pm[pm["slice"] == s])
            doc["without_structures_among_the_added_gnps_molecules"]["readings"][f"{g}_{s}"] = row(pm[(pm["slice"] == s) & ~pm.molecule_id.isin(shared)])
    cross = json.loads(CROSSFIT.read_text())
    null = json.loads((NULL / "screen.json").read_text())
    pick = ("n", "base_mrr", "candidate_mrr", "delta", "ci95", "better", "worse")
    doc["gap_crossfit"] = {"path": str(CROSSFIT.relative_to(ROOT)), "sha256": file_hash(CROSSFIT),
                           "what": "the cross-fitted gain on the GLACIER-clean dev molecules (almost all gnps), arms with GLACIER's columns",
                           "groups": {g: {k: cross["groups"][g][k] for k in pick} for g in ("class1_refs", "class2_A")}}
    doc["null_control"] = {"path": str(NULL / "screen.json"), "sha256": file_hash(NULL / "screen.json"),
                           "what": "a random column fitted the same way at the same rounds, read on the GLACIER-clean dev molecules: the screen's noise",
                           "groups": {g: {k: null["groups"][g][k] for k in pick} for g in ("class1_refs", "class2_A")},
                           "slices": {k: v for k, v in null.get("slices", {}).items() if k.split("_")[-1] in ("np", "tb")}}
    doc["reader"] = {k: rd[k] for k in ("what", "why_not_quickscreen_read", "models", "keep_ids", "rank_check")}
    doc["fits"] = {"gnps_ng": {k: v for k, v in fit_doc.items() if k != "features"},
                   "base_ng": {k: v for k, v in base_fit.items() if k != "features"} | {"model_sha256": file_hash(BASE_NG / "model.json")},
                   "fit_procedure_check": check}
    doc["git_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    atomic_json(RESULTS / "transfer.json", doc)
    lines = ["| group, slice | n | base_ng | gnps_ng | delta [95 %] | better / worse | rank 1: base, candidate |", "|---|---|---|---|---|---|---|"]

    def line(name: str, g: dict | None) -> str:
        if g is None:
            return f"| {name} | 0 | | | | | |"
        return (f"| {name} | {g['n']} | {g['base_mrr']:.4f} | {g['candidate_mrr']:.4f} | {g['delta']:+.4f} [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] "
                f"| {g['better']} / {g['worse']} | {g['base_rank1']}, {g['candidate_rank1']} |")

    lines += [line(name, g) for name, g in doc["readings"].items()]
    lines += ["", f"Without the {len(shared)} held-out molecules whose answer is also an added gnps training molecule's:", "", lines[0], lines[1]]
    lines += [line(name, g) for name, g in doc["without_structures_among_the_added_gnps_molecules"]["readings"].items()]
    lines += ["", "| beside it (GLACIER-clean dev set) | n | base | candidate | delta [95 %] | better / worse |", "|---|---|---|---|---|---|"]
    for label, src in (("gap-crossfit", doc["gap_crossfit"]["groups"]), ("null control", doc["null_control"]["groups"])):
        for g, v in src.items():
            lines.append(f"| {label} {g} | {v['n']} | {v['base_mrr']:.4f} | {v['candidate_mrr']:.4f} | {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] "
                         f"| {v['better']} / {v['worse']} |")
    (RESULTS / "screen_np.md").write_text("\n".join(lines) + "\n")
    for src, name in ((GNPS_NG / "fit.json", "fit_gnps_ng.json"), (BASE_NG / "fit.json", "fit_base_ng.json")):
        (RESULTS / name).write_text(src.read_text())
    print("\n".join(lines), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--check", action="store_true", help="fit tier 2 only through this script and require base_ng's trees")
    sub.add_parser("read")
    sub.add_parser("report")
    a = ap.parse_args()
    {"fit": fit, "read": read, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
