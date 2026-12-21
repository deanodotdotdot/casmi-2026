"""Fixed missing-feature experiments; run with python -I and MASS_SPEC_INPUT_ROOT.

prep; fold {control,detail,losses,combined} K [--seed S]; report ARM [--seed S].
Shared artifacts are read-only. Every output is private to this worktree.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from labtools.artifacts import atomic_json
from labtools.evaluate import ids_file
from predict.scorers import fragdetail as D
from rankers import quickscreen as Q
from rankers.gap_crossfit import crossfit as C

OUT = ROOT / "build/missing_features"
RESULTS = ROOT / "results/missing_features"
SOURCE = Q.INPUT.parent / "mass-spec-gap-crossfit2/build/gap_crossfit2"
ARMS = {"control": (), "detail": D.DETAIL_COLUMNS, "losses": D.LOSS_COLUMNS, "combined": D.COLUMNS}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def keys(df):
    for c in Q.KEY:
        df[c] = df[c].astype(str)
    return df


def worker(task):
    mid, rows, candidate_keys, smiles = task
    raw, formula = D.raw_features(rows, smiles)
    f = pd.DataFrame(raw, columns=D.COLUMNS[:len(D.RAW)])
    f["molecule_id"], f["candidate_key"], f["composition"] = mid, candidate_keys, formula
    return f


def join_raw(view, raw):
    f = view.merge(raw, on=["molecule_id", "candidate_key"], how="left", sort=False,
                   validate="many_to_one", indicator=True)
    assert (f._merge == "both").all()
    raw_cols = list(D.COLUMNS[:len(D.RAW)])
    x = f[raw_cols].to_numpy(np.float64)
    full = np.full((len(f), len(D.COLUMNS)), np.nan)
    for idx in f.groupby(["condition", "molecule_id"], sort=False).indices.values():
        full[idx] = D.centered(x[idx], f.composition.iloc[idx].tolist(), f.candidate_key.iloc[idx].tolist())
    assert not np.isinf(full).any()
    return pd.concat([f[Q.KEY], pd.DataFrame(full, columns=D.COLUMNS)], axis=1)


def prep(a):
    t0 = time.time()
    (OUT / "blocks").mkdir(parents=True, exist_ok=False)
    (OUT / "tables").mkdir()
    meta, base_features = C.champion()
    fold_doc = json.loads((SOURCE / "folds.json").read_text())
    committed = json.loads((ROOT / "results/gap/crossfit/folds.json").read_text())
    assert fold_doc["fold"] == committed["fold"]
    keep = set().union(*(ids_file(SOURCE / f"fold{k}_ids.txt") for k in range(5)))
    final_ids = ids_file(ROOT / "benchmark/frozen/final_slice_t1.txt")
    assert not keep & final_ids
    views = {n: keys(pd.read_parquet(SOURCE / "frames" / f"{n}.parquet", columns=Q.KEY)) for n in C.FRAMES}
    for v in Q.VARIANTS:
        f = keys(pd.read_parquet(Q.INPUT / f"build/merge/rerank_{Q.SUFFIX[v]}.parquet", columns=Q.KEY))
        views[v] = f[f.molecule_id.isin(keep) & f.condition.isin(["class1", "class2"])].reset_index(drop=True)
    assert all(not set(f.molecule_id) & final_ids for f in views.values())
    for k in range(5):
        assert json.loads((SOURCE / f"fold{k}/model.json").read_text())["features"] == base_features
    union = pd.concat([f[["molecule_id", "candidate_key"]] for f in views.values()]).drop_duplicates()
    needed = set(union.candidate_key)
    maps = [Q.INPUT / "build/rankers/_common/key_smiles.parquet"] + sorted((Q.INPUT / "build/rankers/scope").glob("key_smiles_*top300.parquet"))
    lookup = {}
    for path in maps:
        m = pd.read_parquet(path)
        lookup.update(zip(m.molecule_key.astype(str), m.smiles))
    missing = needed - lookup.keys()
    if missing:
        m = pd.read_parquet(Q.INPUT / "build/pool/pool.parquet", columns=["molecule_key", "smiles"],
                            filters=[("molecule_key", "in", sorted(missing))])
        lookup.update(zip(m.molecule_key.astype(str), m.smiles))
    assert not needed - lookup.keys(), f"SMILES missing for {len(needed - lookup.keys())} keys"
    mids = set(union.molecule_id)
    queries = pd.concat([pd.read_parquet(Q.INPUT / f"build/benchmark/tier{tier}_queries.parquet",
                                       filters=[("molecule_id", "in", sorted(mids))]) for tier in (1, 2)], ignore_index=True)
    queries.molecule_id = queries.molecule_id.astype(str)
    assert not set(queries.molecule_id) & final_ids
    qgroups = {m: g for m, g in queries.groupby("molecule_id", sort=False)}
    tasks = [(m, qgroups[m], sorted(g.candidate_key), [lookup[k] for k in sorted(g.candidate_key)])
             for m, g in union.groupby("molecule_id", sort=True)]
    Q.log(f"raw features: {len(tasks)} molecules, {len(union):,} candidate pairs, {a.processes} workers")
    raw = []
    with get_context("spawn").Pool(a.processes) as pool:
        for i, f in enumerate(pool.imap_unordered(worker, tasks, chunksize=1), 1):
            raw.append(f)
            if i % 50 == 0:
                Q.log(f"raw features: {i}/{len(tasks)} molecules, {time.time() - t0:.0f}s")
    raw = pd.concat(raw, ignore_index=True).sort_values(["molecule_id", "candidate_key"]).reset_index(drop=True)
    raw.to_parquet(OUT / "raw.parquet", index=False)
    # Verify union caching/centering against the actual serving scorer on several lists.
    parity = []
    for name in ("t2_plain", "ordinary", "resampled"):
        f = views[name]
        for _, small in list(f.groupby(["condition", "molecule_id"], sort=False))[:2]:
            from predict.scorers import Context, MoleculeInput, check_output
            mid = small.molecule_id.iloc[0]
            ks = small.candidate_key.tolist()
            mol = MoleculeInput(mid, qgroups[mid], ks, [lookup[k] for k in ks])
            served = check_output(D.SCORER, [mol], D.SCORER.score([mol], Context("serve")))[mid]
            cached = join_raw(small.reset_index(drop=True), raw)[list(D.COLUMNS)].to_numpy()
            np.testing.assert_array_equal(served, cached)
            parity.append({"view": name, "molecule": mid, "rows": len(ks), "exact": True})
    rec = {"source": str(SOURCE), "source_folds_sha256": sha(SOURCE / "folds.json"),
           "base_features": base_features, "new_features": list(D.COLUMNS), "table_serving_parity": parity,
           "raw_pairs": len(raw), "molecules": len(tasks), "final_slice_overlap": 0,
           "smiles_sources": {str(p): sha(p) for p in maps}, "blocks": {}}
    for name, view in views.items():
        block = join_raw(view, raw)
        path = OUT / "blocks" / f"{name}.parquet"
        block.to_parquet(path, index=False)
        rec["blocks"][name] = {"rows": len(block), "molecules": int(view.molecule_id.nunique()), "sha256": sha(path)}
        if name in Q.VARIANTS:
            base = keys(pd.read_parquet(Q.BASE / "tables" / f"{name}.parquet"))
            table = block.merge(base, on=Q.KEY, how="left", validate="one_to_one", indicator=True, sort=False)
            assert (table._merge == "both").all()
            table.drop(columns="_merge").to_parquet(OUT / "tables" / f"{name}.parquet", index=False)
        Q.log(f"block {name}: {len(block):,} rows")
    rec["seconds"] = round(time.time() - t0, 1)
    atomic_json(RESULTS / "prep.json", rec)


def fold(a):
    import xgboost as xgb
    from benchmark import merge_rerank as mr
    from labtools.evaluate import evaluate
    from labtools.stages.stack_fit import FrameTier, legacy_settings
    from predict.rerank import TreeModel, export_xgb
    from rankers.gap_crossfit2 import crossfit2 as X
    t0 = time.time()
    out = OUT / f"{a.arm}_seed{a.seed}" / f"fold{a.k}"
    out.mkdir(parents=True, exist_ok=False)
    meta, base_features = C.champion()
    additions = list(ARMS[a.arm])
    features = base_features + additions
    folds = json.loads((SOURCE / "folds.json").read_text())["fold"]
    train = {m for m, k in folds.items() if k != a.k}
    read_ids = ids_file(SOURCE / f"fold{a.k}_ids.txt")
    assert not train & read_ids
    frames = {}
    for name in C.FRAMES:
        f = keys(pd.read_parquet(SOURCE / "frames" / f"{name}.parquet"))
        if additions:
            block = pd.read_parquet(OUT / "blocks" / f"{name}.parquet", columns=Q.KEY + additions)
            f = f.merge(block, on=Q.KEY, how="left", validate="one_to_one", sort=False, indicator=True)
            assert (f._merge == "both").all()
            f = f.drop(columns="_merge")
        if name.startswith("t1_"):
            f = f[f.molecule_id.isin(train)]
        frames[name] = f
    plain = pd.concat([frames["t2_plain"], frames["t1_plain"]], ignore_index=True)
    regrouped = pd.concat([frames["t2_regrouped"], frames["t1_regrouped"]], ignore_index=True)
    assert not (set(plain.molecule_id) | set(regrouped.molecule_id)) & read_ids
    aug = X.Reweighted(FrameTier(plain, set(plain.molecule_id), features),
                       FrameTier(regrouped, set(regrouped.molecule_id), features), .2)
    del frames, plain, regrouped, f
    gc.collect()
    with legacy_settings(meta["max_rounds"], 8):
        tr = aug.trained
        params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED,
                  **meta["setting"], "seed": a.seed}
        w = aug.weights(2.)
        d, _ = mr.dmatrix(aug.matrix(features)[tr], aug.y[tr].astype(int), w[tr], aug.group[tr], "rank:ndcg", features)
        Q.log(f"{a.arm} seed{a.seed} fold{a.k}: training {len(features)} features, 720 rounds")
        fitted = mr.Fitted(xgb.train(params, d, 720), features)
    model = export_xgb(fitted.model, features, {**meta, "scorers": [], "rounds": 720, "variant": "A", "seed": a.seed,
                                               "trained_on": f"missing-features fold {a.k}, excluding reading molecules"})
    # Missing-value-only splits may export infinity; finite float32 extrema preserve routing.
    clipped = 0
    for tree in model["trees"]:
        thresholds = np.asarray(tree["threshold"], np.float64)
        assert not np.isnan(thresholds).any()
        clipped += int(np.isinf(thresholds).sum())
        tree["threshold"] = np.clip(thresholds, -np.finfo(np.float32).max, np.finfo(np.float32).max).tolist()
        assert np.isfinite(tree["value"]).all()
    model["meta"]["infinite_thresholds_clipped"] = clipped
    matrix = aug.matrix(features)
    pred = fitted.raw(matrix)
    exported = TreeModel(model).raw(matrix)
    np.testing.assert_allclose(exported, pred, atol=1e-5, rtol=0)
    record = {"arm": a.arm, "fold": a.k, "seed": a.seed, "features": len(features), "rounds": 720,
              "threads": 8, "params": params, "weight": dict(X.LAST), "read_molecules_in_training": 0,
              "rows": int(aug.n), "export_max_abs_difference": float(np.max(np.abs(exported - pred))),
              "baseline_model_sha256": sha(SOURCE / f"fold{a.k}/model.json"),
              "gain": fitted.model.get_score(importance_type="total_gain")}
    if a.arm == "control" and a.seed == 0:
        saved = TreeModel(json.loads((SOURCE / f"fold{a.k}/model.json").read_text())).raw(matrix)
        record["baseline_refit_max_abs_difference"] = float(np.max(np.abs(exported - saved)))
        np.testing.assert_array_equal(exported, saved)
    atomic_json(out / "model.json", model)
    record["model_sha256"] = sha(out / "model.json")
    record["fit_seconds"] = round(time.time() - t0, 1)
    atomic_json(out / "fit.json", record)
    del matrix, d, aug, pred, exported, fitted
    gc.collect()
    read(a)


def read(a):
    """Evaluate an already fitted model, also allowing recovery from reader plumbing errors."""
    from labtools.evaluate import evaluate
    t0 = time.time()
    out = OUT / f"{a.arm}_seed{a.seed}" / f"fold{a.k}"
    assert not (out / "evaluation/result.json").exists(), "completed readings cannot be overwritten"
    record = json.loads((out / "fit.json").read_text())
    additions = list(ARMS[a.arm])
    read_ids = ids_file(SOURCE / f"fold{a.k}_ids.txt")
    # Early jobs inherited champion scorer names, which describe only 92 columns.
    # Partial blocks use the explicit model feature order; keep the original model
    # and its hash, and export a reader copy with exactly the same trees/features.
    original = json.loads((out / "model.json").read_text())
    reader_path = out / "model.json"
    if original["meta"].get("scorers"):
        original["meta"]["scorers"] = []
        reader_path = out / "reader_model.json"
        atomic_json(reader_path, original)
        record["reader_metadata_repair"] = "Remove inherited scorer names; use explicit feature order; identical trees"
    record["reader_model_sha256"] = sha(reader_path)
    if (out / "evaluation").exists():
        (out / "evaluation").rename(out / "evaluation_incomplete")
    base_tables = {v: Q.BASE / "tables" / f"{v}.parquet" for v in Q.VARIANTS}
    tables = {v: OUT / "tables" / f"{v}.parquet" for v in Q.VARIANTS} if additions else base_tables
    keep = str(SOURCE / f"fold{a.k}_ids.txt")
    baseline_model = SOURCE / f"fold{a.k}/model.json" if a.seed == 0 else OUT / f"control_seed{a.seed}/fold{a.k}/model.json"
    candidate = Q.spec(f"mf-{a.arm}-{a.k}", reader_path, tables, keep)
    baseline = Q.spec(f"crossfit2-{a.k}", baseline_model, base_tables, keep)
    result = evaluate(candidate, baseline, json.loads((ROOT / "suites/dev-v2-top300.json").read_text()),
                      out / "evaluation", input_root=Q.INPUT)
    assert set(result["selection"]["molecule_ids"]) == read_ids
    if a.seed == 0:
        old = json.loads((SOURCE / f"fold{a.k}/evaluation/result.json").read_text())
        for group in Q.GROUPS:
            now = pd.DataFrame(result["per_molecule"][group]).sort_values("molecule_id")
            before = pd.DataFrame(old["per_molecule"][group]).sort_values("molecule_id")
            for c in ("rr", "rank"):
                np.testing.assert_array_equal(now[f"baseline_{c}"].to_numpy(), before[f"candidate_{c}"].to_numpy())
        record["saved_baseline_rank_parity"] = True
    record["total_seconds"] = round(record["fit_seconds"] + time.time() - t0, 1)
    atomic_json(out / "verification.json", {k: v for k, v in record.items() if k != "gain"})
    Q.log(f"{a.arm} seed{a.seed} fold{a.k}: complete in {record['total_seconds']}s")


def report(a):
    from rankers import realistic as R
    target = RESULTS / f"{a.arm}_seed{a.seed}.json"
    assert not target.exists(), "completed evidence cannot be overwritten"
    refs = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    doc = {"arm": a.arm, "seed": a.seed, "baseline": "gap-crossfit2" if a.seed == 0 else f"control seed {a.seed}",
           "scope": "adaptive development; no final slice; public-board noise floor 0.03", "groups": {},
           "test_like": {}, "per_fold": {}, "fits": {}}
    per = {g: [] for g in Q.GROUPS}
    for k in range(5):
        path = OUT / f"{a.arm}_seed{a.seed}" / f"fold{k}"
        result = json.loads((path / "evaluation/result.json").read_text())
        doc["fits"][str(k)] = json.loads((path / "verification.json").read_text())
        doc["per_fold"][str(k)] = {}
        for g in Q.GROUPS:
            f = pd.DataFrame(result["per_molecule"][g])
            f["fold"], f["group"] = k, g
            per[g].append(f)
            doc["per_fold"][str(k)][g] = float((f.candidate_rr - f.baseline_rr).mean())
    def row(f):
        d = (f.candidate_rr - f.baseline_rr).to_numpy()
        return {"n": len(f), "baseline_mrr": float(f.baseline_rr.mean()), "candidate_mrr": float(f.candidate_rr.mean()),
                "delta": float(d.mean()), "ci95": Q.boot_mean([(d, 1.)]),
                "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    parts, diffs, pm = {}, {}, []
    name_of = {"class1_refs": R.CLASS1, "class2_A": R.CLASS2A,
               "regrouped_kept": R.REGROUPED, "regrouped_resampled": R.REGROUPED_RESAMPLED}
    for g in Q.GROUPS:
        f = pd.concat(per[g], ignore_index=True).sort_values("molecule_id").reset_index(drop=True)
        assert len(f) == C.EXPECTED_N[g] and not f.molecule_id.duplicated().any()
        pm.append(f)
        doc["groups"][g] = row(f)
        d = (f.candidate_rr - f.baseline_rr).to_numpy()
        if g in name_of:
            parts[name_of[g]] = (f.molecule_id.to_numpy(), d)
        zero = f.molecule_id.map(refs).eq("0").to_numpy()
        diffs[g] = d if g == "class1_refs" else d[zero]
        if g != "class1_refs":
            doc["test_like"][g] = row(f[zero])
    doc["expected_board"] = R.board_reading(parts, regrouped="mean")
    r0 = (diffs["regrouped_kept"] + diffs["regrouped_resampled"]) / 2
    weighted = [(diffs["class1_refs"], Q.P1), (diffs["class2_A"], Q.P2A), (r0, Q.P2B)]
    doc["test_like"]["board"] = {"delta": float(sum(w * d.mean() for d, w in weighted)), "ci95": Q.boot_mean(weighted),
                                      "weights": [Q.P1, Q.P2A, Q.P2B]}
    pd.concat(pm).to_csv(RESULTS / f"{a.arm}_seed{a.seed}_per_molecule.csv", index=False)
    atomic_json(target, doc)
    print(json.dumps({k: doc[k] for k in ("arm", "groups", "expected_board", "test_like")}, indent=2), flush=True)


def batch(a):
    """Independent folds fill the available cores; each fit keeps its pinned 8 threads."""
    from concurrent.futures import ThreadPoolExecutor
    logdir = OUT / "logs"
    logdir.mkdir(exist_ok=True)
    def run(job):
        arm, k = job
        path = logdir / f"{arm}_seed{a.seed}_fold{k}.log"
        with path.open("x") as log:
            command = [sys.executable, "-I", str(Path(__file__).resolve()), "fold", arm, str(k), "--seed", str(a.seed)]
            done = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        Q.log(f"{arm} fold{k}: exit {done.returncode}; {path}")
        return {"arm": arm, "fold": k, "exit": done.returncode, "log": str(path)}
    jobs = [(arm, k) for k in range(5) for arm in a.arms]
    with ThreadPoolExecutor(max_workers=max(1, len(os.sched_getaffinity(0)) // 8)) as pool:
        results = list(pool.map(run, jobs))
    atomic_json(OUT / f"batch_{'_'.join(a.arms)}_seed{a.seed}.json", results)
    assert all(r["exit"] == 0 for r in results), "see fold logs"


def audit(a):
    """Input provenance and train/reader feature parity, without reading any outcomes."""
    target = RESULTS / "audit.json"
    assert not target.exists()
    rec = {"code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "source_frames": {n: sha(SOURCE / "frames" / f"{n}.parquet") for n in C.FRAMES},
           "query_inputs": {str(t): sha(Q.INPUT / f"build/benchmark/tier{t}_queries.parquet") for t in (1, 2)},
           "scorer_sha256": sha(ROOT / "predict/scorers/fragdetail.py"), "training_reader_parity": {}}
    for train_name, read_name in (("t1_plain", "ordinary"), ("t1_regrouped", "resampled")):
        train = pd.read_parquet(OUT / "blocks" / f"{train_name}.parquet")
        train = train[train.condition.isin(["class1", "class2"])].reset_index(drop=True)
        reader = pd.read_parquet(OUT / "blocks" / f"{read_name}.parquet")
        joined = train[Q.KEY].merge(reader, on=Q.KEY, how="left", validate="one_to_one", sort=False, indicator=True)
        assert (joined._merge == "both").all()
        np.testing.assert_array_equal(train[list(D.COLUMNS)].to_numpy(), joined[list(D.COLUMNS)].to_numpy())
        rec["training_reader_parity"][train_name] = {"rows": len(train), "exact": True}
    raw = pd.read_parquet(OUT / "raw.parquet")
    rec["raw_columns"] = {c: {"missing_share": float(raw[c].isna().mean()),
                              "nonzero_share": float((raw[c].fillna(0) != 0).mean())}
                          for c in D.COLUMNS[:len(D.RAW)]}
    atomic_json(target, rec)
    print(json.dumps(rec["training_reader_parity"]), flush=True)


def conclude(a):
    """Record the predeclared follow-up gates and descriptive split-gain usage."""
    target = RESULTS / "decision.json"
    assert not target.exists()
    docs = {arm: json.loads((RESULTS / f"{arm}_seed0.json").read_text()) for arm in ("detail", "losses")}
    decision = {"rule_source": "results/missing_features/candidate.md", "arms": {},
                "combine_triggered": all(d["expected_board"]["0.2"]["delta"] > 0 and
                                         d["test_like"]["board"]["delta"] > 0 for d in docs.values())}
    usage = {}
    for arm, doc in docs.items():
        board, test = doc["expected_board"]["0.2"], doc["test_like"]["board"]
        decision["arms"][arm] = {"weighted_dev": board, "test_like": test,
                                  "seed1_triggered": board["ci95"][0] > 0}
        gains, times = [], []
        for k in range(5):
            fit = json.loads((OUT / f"{arm}_seed0/fold{k}/fit.json").read_text())
            g = fit["gain"]
            total = sum(g.values())
            gains.append({c: v / total for c, v in g.items()})
            times.append(fit["fit_seconds"])
        mean = {c: float(np.mean([g.get(c, 0) for g in gains])) for c in ARMS[arm]}
        usage[arm] = {"mean_new_feature_gain_share": sum(mean.values()),
                      "per_fold_new_gain_share": [sum(g.get(c, 0) for c in ARMS[arm]) for g in gains],
                      "top_new_features": dict(sorted(mean.items(), key=lambda item: -item[1])[:12]),
                      "fit_seconds": times,
                      "interpretation": "Training split-gain usage is descriptive, not evidence of predictive improvement."}
    atomic_json(target, decision)
    atomic_json(RESULTS / "gain_usage.json", usage)
    control = json.loads((OUT / "control_seed0/fold0/verification.json").read_text())
    atomic_json(RESULTS / "control.json", control)
    print(json.dumps({"decision": decision, "gain_usage": usage}, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prep")
    prepare.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    sub.add_parser("audit")
    sub.add_parser("conclude")
    b = sub.add_parser("batch")
    b.add_argument("arms", nargs="+", choices=ARMS)
    b.add_argument("--seed", type=int, default=0)
    for command in ("fold", "read", "report"):
        parser = sub.add_parser(command)
        parser.add_argument("arm", choices=ARMS)
        parser.add_argument("--seed", type=int, default=0)
        if command in ("fold", "read"):
            parser.add_argument("k", type=int, choices=range(5))
    a = p.parse_args()
    globals()[a.command](a)
