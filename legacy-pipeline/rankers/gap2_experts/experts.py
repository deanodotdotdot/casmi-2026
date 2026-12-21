"""gap2-experts: two sets of trees, chosen per list by whether the library has a hit (second gap round, 6 November 2026).

Question. Do two sets of trees, one fitted on the training lists that have a library hit and one on those that have
none, each applied to the dev lists of its own kind, read better than the single base model?

Design (fixed in build/lab/task.md before the run; one candidate, no tuning):
- the gate, per list (one (condition, molecule_id) of a table): "hit" if any of its rows has lib_above_cutoff == 1,
  else "none"; served columns only, no label;
- training rows: the quick screen's base arm's (rankers/quickscreen.py fit: tier 2, the regrouped lists at the
  recorded weight share, the same query weights), split by the gate: every plain list (five conditions) and every
  regrouped list goes to one expert; each expert is fitted on its lists only with the champion's 92 columns and
  setting, 720 rounds, 8 threads, seed 0, by the xgb.train call of rankers/gap_crossfit/crossfit.py's fold; no weight
  is rescaled;
- reading: for every class1 and class2 row of the GLACIER-clean dev molecules in the suite's three tables the routed
  margin (the "hit" expert's on rows of "hit" lists, the "none" expert's on the others), written as a one-column score
  table per variant and read by labtools.evaluate.evaluate as a column experiment against the shared base model
  (build/quickscreen/base on its own tables), then reported as rankers/quickscreen.py read reports;
- check before the routed read: the same column path with the base model's own margin must reproduce the base arm
  (every row's rank equal, every paired difference 0).

  python -I rankers/gap2_experts/experts.py fit      # the two experts (build/gap2_experts/{hit,none})
  python -I rankers/gap2_experts/experts.py scores   # the three margins and the gate on the reader's rows
  python -I rankers/gap2_experts/experts.py check    # the column path against the base model: must be identical
  python -I rankers/gap2_experts/experts.py read     # the routed read -> results/gap2/experts/experts.json, screen.md

Inputs are read from MASS_SPEC_INPUT_ROOT; outputs go to build/gap2_experts and results/gap2/experts only.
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

OUT = ROOT / "build/gap2_experts"
RESULTS = ROOT / "results/gap2/experts"
ROUNDS, THREADS, SEED = 720, 8, 0
EXPERTS = ("hit", "none")
GATE = "lib_above_cutoff"
LIST = ["condition", "molecule_id"]
GROUP_TABLE = {"class1_refs": ("ordinary", "class1"), "class2_A": ("ordinary", "class2"), "class2_B": ("ordinary", "class2"),
               "regrouped_kept": ("kept", "class2"), "regrouped_resampled": ("resampled", "class2")}
NOISE = {"source": "results/gap/bag/README.md (four reseeds of the base arm, each minus seed 0: the largest absolute difference)",
         "group": 0.017, "group_other_than_class2_B": 0.009, "refs0_subset": 0.032, "refs0_subset_other_than_class2_B": 0.016,
         "expected_board": 0.0013, "test_like_board": 0.0029}


def suite_doc() -> dict:
    return json.loads((ROOT / "suites/dev-v2-top300.json").read_text())


def dev_ids(suite: dict) -> list[str]:
    """The molecules the evaluator selects: the frozen tier-1 molecules outside the final slice, GLACIER-clean."""
    from labtools.evaluate import ids_file
    from rankers import realistic as R
    frozen = json.loads((ROOT / suite["frozen"]).read_text())["molecules"]
    ids = sorted((set(frozen) - ids_file(ROOT / suite["exclude"])) & ids_file(Q.INPUT / Q.KEEP_IDS))
    if not len(ids) or not R.dev_mask(np.array(ids)).all():
        raise SystemExit("a final-slice molecule among the molecules to score")
    return ids


def specs() -> tuple[dict, dict, dict]:
    """(the column check, the routed arm, the shared base model's spec as rankers/quickscreen.py's `spec` builds it)."""
    base_tables = {v: Q.BASE / "tables" / f"{v}.parquet" for v in Q.VARIANTS}
    base = Q.spec("quickscreen-base", Q.BASE / "model.json", base_tables)

    def column(name: str, col: str, folder: str) -> dict:
        return {"version": 1, "name": name, "column": col, "scores": {v: str(OUT / "scores" / folder / f"{v}.parquet") for v in Q.VARIANTS},
                "keep_ids": Q.KEEP_IDS, "training_exclusions": Q.EXCLUSIONS}

    return column("gap2-experts-column-check", "base_margin", "check"), column("gap2-experts-routed", "routed_margin", "routed"), base


def fit(a) -> None:
    import xgboost as xgb
    import benchmark.merge_rerank as mr
    from labtools.artifacts import atomic_json, file_hash
    from labtools.stages.common import ids
    from labtools.stages.stack_fit import FrameTier, _training_frame, legacy_settings
    from predict.rerank import TreeModel, export_xgb
    from rankers import regroup
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for e in EXPERTS:
        (OUT / e).mkdir(exist_ok=False)
    champion = json.loads((Q.BUNDLE / "model/model.json").read_text())
    meta, features = champion["meta"], list(champion["features"])
    base_fit = json.loads((Q.BASE / "fit.json").read_text())
    # the base arm's record predates the `seed` field: it was fitted with the recipe's seed, 0 (benchmark.merge_rerank.XGB_FIXED)
    if base_fit["features"] != features or base_fit["rounds"] != ROUNDS or base_fit["threads"] != THREADS or base_fit.get("seed", 0) != SEED:
        raise SystemExit("the base arm is not the champion's columns at 720 rounds, 8 threads, seed 0")
    inputs = Q.bundle_inputs()  # from here to `aug`: rankers/quickscreen.py fit without blocks, drops or weights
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
    if base_fit["rows"] != {"ordinary": plain.n, "regrouped": retier.n} or base_fit["training_molecules"] != len(plain.ids):
        raise SystemExit("the training rows are not the base arm's")

    # the gate: a list (one query of the fit) is "hit" if any of its rows has lib_above_cutoff == 1
    lib = np.r_[frame[GATE].to_numpy(np.float64), rframe[GATE].to_numpy(np.float64)] == 1.0
    hit_group = np.zeros(int(aug.group.max()) + 1, bool)
    np.logical_or.at(hit_group, aug.group, lib)
    row_hit = hit_group[aug.group]
    kind = np.r_[plain.cond, np.full(retier.n, "regrouped")]
    first = np.unique(aug.group, return_index=True)[1]
    has_answer = np.zeros(len(hit_group), bool)
    np.logical_or.at(has_answer, aug.group, aug.y)
    lists = pd.DataFrame({"kind": kind[first], "hit": hit_group[aug.group[first]], "answer": has_answer[aug.group[first]]})
    split = {k: {"lists": int(len(g)), "hit": int(g.hit.sum()), "hit_share": round(float(g.hit.mean()), 4),
                 "with_answer_row": {"hit": int((g.hit & g.answer).sum()), "none": int((~g.hit & g.answer).sum())}}
             for k, g in lists.groupby("kind", sort=False)}
    Q.log(f"{plain.n} plain rows of {len(plain.ids)} molecules, {retier.n} regrouped rows of {len(retier.ids)}; lists with a hit: "
          + ", ".join(f"{k} {v['hit']}/{v['lists']}" for k, v in split.items()))

    setting = meta["setting"]
    X, y, weights = aug.matrix(features), aug.y.astype(int), aug.weights(2.0)
    mols = {}
    with legacy_settings(meta["max_rounds"], THREADS):  # as rankers/gap_crossfit/crossfit.py fold, over each expert's lists
        params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED, **setting}
        if params["seed"] != SEED or params["nthread"] != THREADS:
            raise SystemExit("seed or threads differ from the base arm's")
        for e in EXPERTS:
            t1 = time.time()
            tr = aug.trained & (row_hit if e == "hit" else ~row_hit)
            d, _ = mr.dmatrix(X[tr], y[tr], weights[tr], aug.group[tr], "rank:ndcg", features)
            fitted = mr.Fitted(xgb.train(params, d, ROUNDS), features)
            model = export_xgb(fitted.model, features, {
                "top": meta["top"], "table_tag": None, "rounds": ROUNDS, "setting": setting, "objective": "rank:ndcg", "weighting": "2:1",
                "variant": "A", "trained_on": f"tier 2, the lists whose gate is '{e}' (rankers/gap2_experts/experts.py)",
                "retier_train": "resample", "retier_weight_share": meta["retier_weight_share"], "max_rounds": meta["max_rounds"],
                "plain_validation": meta["plain_validation"]})
            if not np.allclose(TreeModel(model).raw(X[tr]), fitted.raw(X[tr]), atol=1e-5, rtol=0):
                raise SystemExit("exported model differs from the fitted booster")
            atomic_json(OUT / e / "model.json", model)
            gain = fitted.model.get_score(importance_type="total_gain")
            gain = {(features[int(k[1:])] if k not in features and k[1:].isdigit() else k): float(v) for k, v in gain.items()}
            total = sum(gain.values()) or 1.0
            queries = np.unique(aug.group[tr], return_index=True)[1]
            mine = lists[lists.hit == (e == "hit")]
            mols[e] = set(np.unique(aug.mol[tr]).tolist())
            record = {"what": f"gap2-experts fit, the '{e}' expert (rankers/gap2_experts/experts.py fit)", "expert": e, "rounds": ROUNDS,
                      "threads": THREADS, "seed": SEED, "features": len(features), "setting": setting,
                      "retier_weight_share": meta["retier_weight_share"], "rows": int(tr.sum()), "queries": int(len(queries)),
                      "lists": {k: int(n) for k, n in mine.kind.value_counts().reindex(list(split)).fillna(0).items()},
                      "lists_with_an_answer_row": int(mine.answer.sum()), "molecules": len(mols[e]),
                      "query_weight_values": sorted({round(float(w), 6) for w in weights[tr][queries]}),
                      "query_weight_sum": round(float(weights[tr][queries].sum()), 4),
                      "gain_share": {c: round(gain[c] / total, 5) for c in sorted(gain, key=gain.get, reverse=True)},
                      "model_sha256": file_hash(OUT / e / "model.json"), "fit_seconds": round(time.time() - t1, 1)}
            atomic_json(OUT / e / "fit.json", record)
            Q.log(f"{e}: {record['rows']} rows in {record['queries']} lists of {record['molecules']} molecules, fitted in {record['fit_seconds']} s")
    doc = {"what": "gap2-experts training split (rankers/gap2_experts/experts.py fit): the base arm's training lists by the gate",
           "gate": f"a list is 'hit' if any of its rows has {GATE} == 1", "lists": split,
           "molecules": {"all": len(plain.ids), "hit": len(mols["hit"]), "none": len(mols["none"]), "in_both": len(mols["hit"] & mols["none"])},
           "rows": {"plain": plain.n, "regrouped": retier.n, "hit": int((aug.trained & row_hit).sum()), "none": int((aug.trained & ~row_hit).sum())},
           "gate_column_values": {str(k): int(v) for k, v in pd.Series(np.r_[frame[GATE].to_numpy(np.float64), rframe[GATE].to_numpy(np.float64)]).value_counts(dropna=False).items()},
           "seconds": round(time.time() - t0, 1)}
    atomic_json(OUT / "train.json", doc)
    print(json.dumps(doc, indent=1), flush=True)


def scores(a) -> None:
    """The base model's and the two experts' margins on the reader's rows, computed as labtools.evaluate.score_frame
    computes a model's (the suite's table joined with the base arm's score table; TreeModel.raw), and the gate."""
    from labtools.artifacts import atomic_json, file_hash
    from labtools.evaluate import join_features
    from predict.rerank import TreeModel
    t0 = time.time()
    for folder in ("check", "routed", "gate"):
        (OUT / "scores" / folder).mkdir(parents=True, exist_ok=False)
    suite = suite_doc()
    ids = dev_ids(suite)
    models = {"base": TreeModel.read(Q.BASE / "model.json"), **{e: TreeModel.read(OUT / e / "model.json") for e in EXPERTS}}
    doc = {"what": "gap2-experts margins on the reader's rows (rankers/gap2_experts/experts.py scores)", "molecules": len(ids), "variants": {}}
    for v in Q.VARIANTS:
        df = pd.read_parquet(Q.INPUT / suite["tables"][v]).drop(columns="is_answer")  # no label is read here
        df["molecule_id"] = df["molecule_id"].astype(str)
        df = df[df["molecule_id"].isin(ids) & df["condition"].isin(["class1", "class2"])].copy().reset_index(drop=True)
        frame = join_features(df, Q.BASE / "tables" / f"{v}.parquet")
        margin = {name: m.raw(frame[list(m.features)].to_numpy(np.float64)).astype(np.float64) for name, m in models.items()}
        if not all(np.isfinite(x).all() for x in margin.values()):
            raise SystemExit("non-finite margin")
        hit = (frame[GATE] == 1).groupby([frame["condition"], frame["molecule_id"]]).transform("any").to_numpy(bool)
        key = frame[Q.KEY].reset_index(drop=True)
        key.assign(base_margin=margin["base"]).to_parquet(OUT / "scores/check" / f"{v}.parquet", index=False)
        key.assign(routed_margin=np.where(hit, margin["hit"], margin["none"])).to_parquet(OUT / "scores/routed" / f"{v}.parquet", index=False)
        gate = frame[LIST].assign(hit=hit).drop_duplicates().reset_index(drop=True)
        if gate.duplicated(LIST).any():
            raise SystemExit("a list with two gates")
        gate.to_parquet(OUT / "scores/gate" / f"{v}.parquet", index=False)
        doc["variants"][v] = {"rows": int(len(frame)), "lists": int(len(gate)), "rows_of_hit_lists": int(hit.sum()),
                              "hit_lists": {c: int(g.hit.sum()) for c, g in gate.groupby("condition")},
                              "lists_by_condition": {c: int(len(g)) for c, g in gate.groupby("condition")},
                              "routed_sha256": file_hash(OUT / "scores/routed" / f"{v}.parquet")}
    doc["seconds"] = round(time.time() - t0, 1)
    atomic_json(OUT / "scores/scores.json", doc)
    print(json.dumps(doc, indent=1), flush=True)


def check(a) -> None:
    """The column path with the base model's own margin against the base model: every row's rank and every
    per-molecule reading must be equal."""
    from labtools import evaluate as E
    from labtools.artifacts import atomic_json
    t0 = time.time()
    if (OUT / "check.json").exists():
        raise SystemExit("build/gap2_experts/check.json exists")
    suite = suite_doc()
    ids = dev_ids(suite)
    cand, _, base = specs()
    inputs = E.Inputs(Q.INPUT)
    keys = E.metric_keys(suite, inputs)
    details = {"column": E.model_details(cand, inputs), "model": E.model_details(base, inputs)}
    rows = {}
    for v in Q.VARIANTS:  # the evaluator's own frame and scoring, both paths, every row
        df = pd.read_parquet(inputs.path(suite["tables"][v]))
        df["molecule_id"] = df["molecule_id"].astype(str)
        df["_metric_key"] = df["candidate_key"].map(keys)
        df = df[df["molecule_id"].isin(ids) & df["condition"].isin(["class1", "class2"])].copy().reset_index(drop=True)
        rc = E.score_frame(df, cand, v, inputs, suite["scope"], details["column"])
        rb = E.score_frame(df, base, v, inputs, suite["scope"], details["model"])
        rows[v] = {"rows": int(len(df)), "rows_with_another_rank": int((rc != rb).sum())}
    result = E.evaluate(cand, base, suite, OUT / "check_evaluation", input_root=Q.INPUT)
    groups = {}
    for g in Q.GROUPS:
        pm = pd.DataFrame(result["per_molecule"][g])
        groups[g] = {"n": int(len(pm)), "base_mrr": round(float(pm.baseline_rr.mean()), 4),
                     "molecules_with_another_rank": int((pm.candidate_rank != pm.baseline_rank).sum()),
                     "largest_abs_paired_difference": float((pm.candidate_rr - pm.baseline_rr).abs().max())}
    passed = all(r["rows_with_another_rank"] == 0 for r in rows.values()) and all(
        g["molecules_with_another_rank"] == 0 and g["largest_abs_paired_difference"] == 0.0 for g in groups.values())
    doc = {"what": "gap2-experts column-path check (rankers/gap2_experts/experts.py check): the base model's own margin read as a "
                   "column against the base model", "passed": passed, "every_row": rows, "groups": groups,
           "molecules": len(result["selection"]["molecule_ids"]), "seconds": round(time.time() - t0, 1)}
    atomic_json(OUT / "check.json", doc)
    print(json.dumps(doc, indent=1), flush=True)
    if not passed:
        raise SystemExit("the column path orders differently from the model path: do not read the routed arm through it")


def row(base_rr: np.ndarray, cand_rr: np.ndarray) -> dict:
    d = cand_rr - base_rr
    if not len(d):
        return {"n": 0}
    return {"n": int(len(d)), "base_mrr": round(float(base_rr.mean()), 4), "candidate_mrr": round(float(cand_rr.mean()), 4),
            "delta": round(float(d.mean()), 4), "ci95": Q.boot_mean([(d, 1.0)]), "better": int((d > 0).sum()), "worse": int((d < 0).sum())}


def fmt(name: str, g: dict) -> str:
    if not g["n"]:
        return f"| {name} | 0 | | | | |"
    return (f"| {name} | {g['n']} | {g['base_mrr']:.4f} | {g['candidate_mrr']:.4f} | {g['delta']:+.4f} [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] "
            f"| {g['better']} / {g['worse']} |")


def read(a) -> None:
    from labtools.artifacts import atomic_json, file_hash
    from labtools.evaluate import evaluate
    from rankers import realistic as R
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "experts.json").exists():
        raise SystemExit("results/gap2/experts/experts.json exists: completed evidence is not overwritten")
    checked = json.loads((OUT / "check.json").read_text())
    if not checked["passed"]:
        raise SystemExit("the column path failed its check")
    suite = suite_doc()
    _, cand, base = specs()
    result = evaluate(cand, base, suite, OUT / "evaluation", input_root=Q.INPUT)
    if len(result["selection"]["molecule_ids"]) != checked["molecules"]:
        raise SystemExit("the routed read selected other molecules than the check")

    # rankers/quickscreen.py read, its code after the `evaluate` call
    refs = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    doc = {"what": "gap2-experts: the routed margin (two experts chosen per list by the gate) minus the quick screen's base model, "
                   "read as a column experiment (rankers/gap2_experts/experts.py read)",
           "base": str(Q.BASE), "base_model_sha256": file_hash(Q.BASE / "model.json"),
           "bootstrap": {"resamples": Q.BOOT, "seed": Q.SEED, "note": "paired, over molecules"},
           "noise_floor": NOISE, "column_path_check": checked, "groups": {}, "test_like": {}, "slices": {}}
    diffs, parts, kept = {}, {}, {}
    name_of = {"class1_refs": R.CLASS1, "class2_A": R.CLASS2A, "regrouped_kept": R.REGROUPED, "regrouped_resampled": R.REGROUPED_RESAMPLED}
    for g in Q.GROUPS:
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
        zero = np.array([refs.get(m) == "0" for m in mol])
        kept[g] = (mol, pm["baseline_rr"].to_numpy(np.float64), pm["candidate_rr"].to_numpy(np.float64), zero)
        if g != "class1_refs":
            diffs[g] = d[zero]
            doc["test_like"][g + "_refs0"] = row(kept[g][1][zero], kept[g][2][zero])
        else:
            diffs[g] = d
    doc["expected_board"] = {term: R.board_reading(parts, regrouped=term) for term in ("kept", "resampled", "mean")}
    regrouped0 = (diffs["regrouped_kept"] + diffs["regrouped_resampled"]) / 2.0  # the same molecules in the same order
    doc["test_like"]["board"] = {
        "definition": f"{Q.P1} x class1_refs + {Q.P2A} x class2_A (refs 0) + {Q.P2B} x mean of the two regrouped tables (refs 0)",
        "delta": round(Q.P1 * float(diffs["class1_refs"].mean()) + Q.P2A * float(diffs["class2_A"].mean()) + Q.P2B * float(regrouped0.mean()), 4),
        "ci95": Q.boot_mean([(diffs["class1_refs"], Q.P1), (diffs["class2_A"], Q.P2A), (regrouped0, Q.P2B)])}

    # the gate: the share of dev lists of each kind per group, and the readings over the lists routed to each expert
    gates = {v: pd.read_parquet(OUT / "scores/gate" / f"{v}.parquet") for v in Q.VARIANTS}
    doc["gate"] = {"definition": f"a list is 'hit' if any of its rows has {GATE} == 1; a group's lists are its molecules' lists of the "
                                 "group's table and condition", "share": {}, "split": {}}
    for g in Q.GROUPS:
        v, cond = GROUP_TABLE[g]
        gt = gates[v][gates[v].condition == cond]
        hit_of = dict(zip(gt.molecule_id.astype(str), gt.hit.astype(bool)))
        mol, b, c, zero = kept[g]
        listed = np.array([m in hit_of for m in mol])  # a molecule without retrieved rows has no list: neither expert scores it
        hit = np.array([bool(hit_of.get(m, False)) for m in mol])
        for name, sub in [(g, np.ones(len(mol), bool))] + ([(g + "_refs0", zero)] if g != "class1_refs" else []):
            doc["gate"]["share"][name] = {"n": int(sub.sum()), "hit": int((sub & hit).sum()), "none": int((sub & listed & ~hit).sum()),
                                          "no_list": int((sub & ~listed).sum()), "hit_share": round(float(hit[sub].mean()), 4) if sub.any() else None}
            for e, m in (("hit", sub & hit), ("none", sub & listed & ~hit)):
                doc["gate"]["split"][f"{name}/{e}"] = row(b[m], c[m])

    # the experts' largest gain shares beside the base's. DEFECT, left as it ran: the fit records' keys are sorted by the
    # JSON writer, so `[:15]` below takes the alphabetically first columns, not the largest. `gains` writes the table
    # that was meant (results/gap2/experts/gain_share.json); this block of experts.json is superseded by it.
    fits ={e: json.loads((OUT / e / "fit.json").read_text()) for e in EXPERTS}
    base_gain = json.loads((Q.BASE / "fit.json").read_text())["gain_share"]
    cols = []
    for source in [list(fits[e]["gain_share"])[:15] for e in EXPERTS] + [list(base_gain)[:15]]:
        cols += [c for c in source if c not in cols]
    doc["gain_share"] = {"note": "the union of each model's 15 largest shares of total gain; base: null where the column is outside the "
                                 "25 largest the base arm's fit.json records",
                         "top15": {**{e: list(fits[e]["gain_share"])[:15] for e in EXPERTS}, "base": list(base_gain)[:15]},
                         "columns": {c: {"base": base_gain.get(c), **{e: fits[e]["gain_share"].get(c, 0.0) for e in EXPERTS}} for c in cols}}
    doc["training"] = json.loads((OUT / "train.json").read_text())
    doc["fits"] = {e: {k: v for k, v in fits[e].items() if k != "gain_share"} for e in EXPERTS}
    doc["scores"] = json.loads((OUT / "scores/scores.json").read_text())
    doc["evaluation"] = {"manifest_sha256": result["manifest_sha256"], "source_commit": result["source"]["git_commit"],
                         "molecules": len(result["selection"]["molecule_ids"])}
    doc["seconds"] = round(time.time() - t0, 1)
    atomic_json(RESULTS / "experts.json", doc)

    lines = ["| group | n | base | routed | delta [95 %] | better / worse |", "|---|---|---|---|---|---|"]
    lines += [fmt(name, g) for name, g in list(doc["groups"].items()) + [(k, v) for k, v in doc["test_like"].items() if k != "board"]]
    mean, board = doc["expected_board"]["mean"], doc["test_like"]["board"]
    lines += ["", "Expected board delta (headline groups, regrouped term the mean of the two tables): " +
              ", ".join(f"p2B {k}: {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in mean.items() if v),
              f"Test-like board delta ({board['definition']}): {board['delta']:+.4f} [{board['ci95'][0]:+.4f}, {board['ci95'][1]:+.4f}]",
              "", "| group, slice | n | base | routed | delta [95 %] |", "|---|---|---|---|---|"]
    for name, g in doc["slices"].items():
        lines.append(f"| {name} | {g['n']} | {g['base_mrr']:.4f} | {g['candidate_mrr']:.4f} | {g['delta']:+.4f} [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] |")
    lines += ["", "Dev lists by the gate:", "", "| group | n | hit | none | no list | hit share |", "|---|---|---|---|---|---|"]
    for name, s in doc["gate"]["share"].items():
        lines.append(f"| {name} | {s['n']} | {s['hit']} | {s['none']} | {s['no_list']} | {s['hit_share']:.3f} |")
    lines += ["", "Readings over the lists routed to each expert:", "", "| group / expert | n | base | routed | delta [95 %] | better / worse |",
              "|---|---|---|---|---|---|"]
    lines += [fmt(name, g) for name, g in doc["gate"]["split"].items()]
    lines += ["", "Shares of total gain (the union of each model's 15 largest):", "", "| column | base | hit expert | none expert |", "|---|---|---|---|"]
    for c, s in doc["gain_share"]["columns"].items():
        lines.append(f"| {c} | {'' if s['base'] is None else format(s['base'], '.4f')} | {s['hit']:.4f} | {s['none']:.4f} |")
    (RESULTS / "screen.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    Q.log(f"read in {doc['seconds']} s -> {RESULTS / 'experts.json'}")


def gains(a) -> None:
    """Each expert's 15 largest shares of total gain beside the base's, read from the fit records (nothing fitted, no
    table read). `read` wrote a `gain_share` block and a last table in screen.md that take the first 15 keys of each
    record; the JSON writer sorts keys, so those are the alphabetically first columns, not the largest. This command
    writes the table that was meant, to its own files; the read's record is left as written."""
    from labtools.artifacts import atomic_json
    if (RESULTS / "gain_share.json").exists():
        raise SystemExit("results/gap2/experts/gain_share.json exists: completed evidence is not overwritten")
    share = {e: json.loads((OUT / e / "fit.json").read_text())["gain_share"] for e in EXPERTS}
    share["base"] = json.loads((Q.BASE / "fit.json").read_text())["gain_share"]  # its 25 largest only
    top = {m: sorted(s, key=s.get, reverse=True)[:15] for m, s in share.items()}
    cols = []
    for m in ("base",) + EXPERTS:
        cols += [c for c in top[m] if c not in cols]
    doc = {"what": "gap2-experts: shares of total gain (rankers/gap2_experts/experts.py gains), read from the fit records",
           "note": "the union of each model's 15 largest shares; base: null where the column is outside the 25 largest that the base "
                   "arm's fit.json records (below its 25th share); rank: the column's place in that model",
           "base_25th_share": min(share["base"].values()), "top15": top,
           "columns": {c: {"base": share["base"].get(c), **{e: share[e].get(c, 0.0) for e in EXPERTS},
                           "rank": {m: (sorted(s, key=s.get, reverse=True).index(c) + 1 if c in s else None) for m, s in share.items()}}
                       for c in cols}}
    atomic_json(RESULTS / "gain_share.json", doc)
    lines = ["| column | base (rank) | hit expert (rank) | none expert (rank) |", "|---|---|---|---|"]
    for c, s in doc["columns"].items():
        r = s["rank"]
        lines.append(f"| {c} | {'below the 25th' if s['base'] is None else format(s['base'], '.4f') + ' (' + str(r['base']) + ')'} "
                     f"| {s['hit']:.4f} ({r['hit']}) | {s['none']:.4f} ({r['none']}) |")
    (RESULTS / "gain_share.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("fit", "scores", "check", "read", "gains"):
        sub.add_parser(name)
    a = ap.parse_args()
    {"fit": fit, "scores": scores, "check": check, "read": read, "gains": gains}[a.command](a)


if __name__ == "__main__":
    main()
