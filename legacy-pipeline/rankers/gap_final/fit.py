"""gap-final: the model of experiment 8 (gap-crossfit2), fitted on tier 2 plus all 609 GLACIER-clean would-be A and B
dev molecules (the user's instruction of 6 November 2026: "build the experiment-8 model").

The recipe is gap-crossfit2's, unchanged, with no fold held out: the quick screen's tier-2 rows, the tier-1 dev
molecules' ordinary rows (five conditions) appended to the plain rows, the would-be-B molecules' regrouped lists
(resampled counts) appended to the regrouped rows, the regrouped lists' query weight scaled so that they carry 0.2 of
the class-2 weight (rankers.gap_crossfit2.crossfit2.Reweighted), the champion's 92 features and setting, 720 rounds,
8 threads, seed 0. The fit is the same xgb.train call as rankers.gap_crossfit.crossfit.fold makes.

  python -I rankers/gap_final/fit.py prep      # gap-crossfit's frames, rebuilt here; they must equal its committed record
  python -I rankers/gap_final/fit.py check     # this module's fit on fold 0's training rows: gap-crossfit2's fold-0 trees, exactly
  python -I rankers/gap_final/fit.py fit       # all 609: predict/rerank_model_<LABEL>.json and results/gap/final/fit.json

The model has no dev reading: its training rows hold the dev molecules. gap-crossfit2's cross-fit is its estimate
(expected board delta +0.017 [+0.010, +0.024] at p2B 0.2); the final slice is its only clean tier-1 read, and this
module does not read it. Inputs are read from MASS_SPEC_INPUT_ROOT; outputs go to build/gap_final, results/gap/final
and the model file only.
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

LABEL = "combined3_regroup_top300_poolstruct_t1"
MODEL = ROOT / "predict" / f"rerank_model_{LABEL}.json"
OUT = ROOT / "build/gap_final"
RESULTS = ROOT / "results/gap/final"
FIRST = ROOT / "results/gap/crossfit"            # gap-crossfit's committed folds.json
SECOND = ROOT / "results/gap/crossfit2"          # gap-crossfit2's committed record (the fold models' sha256)
SECOND_BUILD = Q.INPUT.parent / "mass-spec-gap-crossfit2/build/gap_crossfit2"  # its fold models (not committed; read only)
ROUNDS, THREADS, SHARE = 720, 8, 0.2
C.OUT = OUT   # the reused functions write and read their module's OUT
X.OUT = OUT


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prep(a) -> None:
    C.prep(a)
    mine, first = json.loads((OUT / "folds.json").read_text()), json.loads((FIRST / "folds.json").read_text())
    same = {key: mine[key] == first[key] for key in ("fold", "rows", "molecules", "strata_per_fold", "checks")}
    if not all(same.values()):
        raise SystemExit(f"the frames or folds differ from gap-crossfit's committed record: {same}")
    Q.log("the folds, the frames' row counts and the checks equal gap-crossfit's committed folds.json")


def augmented(train: set) -> X.Reweighted:
    """The training rows: tier 2 plus the tier-1 molecules of `train`, as rankers.gap_crossfit2.crossfit2.augmented."""
    from labtools.stages.stack_fit import FrameTier
    meta, features = C.champion()
    if meta["retier_weight_share"] != SHARE:
        raise SystemExit(f"the recipe's share is {meta['retier_weight_share']}, not {SHARE}")
    f = {name: pd.read_parquet(OUT / "frames" / f"{name}.parquet") for name in C.FRAMES}
    frame = pd.concat([f["t2_plain"], f["t1_plain"][f["t1_plain"].molecule_id.isin(train)]], ignore_index=True)
    rframe = pd.concat([f["t2_regrouped"], f["t1_regrouped"][f["t1_regrouped"].molecule_id.isin(train)]], ignore_index=True)
    for x in (frame, rframe):
        if np.isinf(x[features].to_numpy(np.float64)).any():
            raise SystemExit("infinite training feature values")
    return X.Reweighted(FrameTier(frame, set(frame.molecule_id), features), FrameTier(rframe, set(rframe.molecule_id), features), SHARE)


def train(aug: X.Reweighted):
    """The fit of rankers.gap_crossfit.crossfit.fold: the same parameters, weights and xgb.train call."""
    import xgboost as xgb
    import benchmark.merge_rerank as mr
    from labtools.stages.stack_fit import legacy_settings
    meta, features = C.champion()
    with legacy_settings(meta["max_rounds"], THREADS):
        tr = aug.trained
        params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED, **meta["setting"]}
        weights = aug.weights(2.0)
        d, _ = mr.dmatrix(aug.matrix(features)[tr], aug.y[tr].astype(int), weights[tr], aug.group[tr], "rank:ndcg", features)
        fitted = mr.Fitted(xgb.train(params, d, ROUNDS), features)
    return fitted, weights, params


def check(a) -> None:
    """This module's fit on fold 0's training rows must give gap-crossfit2's fold-0 trees exactly."""
    from labtools.artifacts import atomic_json
    from predict.rerank import export_xgb
    t0 = time.time()
    folds = json.loads((OUT / "folds.json").read_text())["fold"]
    recorded = json.loads((SECOND / "crossfit2.json").read_text())["fits"]["0"]["model_sha256"]
    theirs_path = SECOND_BUILD / "fold0/model.json"
    if sha256(theirs_path) != recorded:
        raise SystemExit("gap-crossfit2's fold-0 model file is not the one its committed record names")
    theirs = json.loads(theirs_path.read_text())
    fitted, _, _ = train(augmented({m for m, f in folds.items() if f != 0}))
    _, features = C.champion()
    mine = export_xgb(fitted.model, features, {})
    same = {"features": mine["features"] == theirs["features"], "n_trees": mine["n_trees"] == theirs["n_trees"],
            "trees": mine["trees"] == theirs["trees"], "base_margin": mine["base_margin"] == theirs["base_margin"]}
    doc = {"what": "gap-final check: rankers/gap_final/fit.py's fit on fold 0's training rows against gap-crossfit2's fold-0 model",
           "their_model": str(theirs_path), "their_model_sha256": recorded, "equal": same, "weight": dict(X.LAST),
           "seconds": round(time.time() - t0, 1)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    atomic_json(RESULTS / "check_fold0.json", doc)
    print(json.dumps(doc, indent=1), flush=True)
    if not all(same.values()):
        raise SystemExit("this module's fit does not reproduce gap-crossfit2's fold-0 model")


def fit(a) -> None:
    from labtools.artifacts import atomic_json
    from predict.rerank import TreeModel, export_xgb
    t0 = time.time()
    if MODEL.exists():
        raise SystemExit(f"{MODEL} exists: completed evidence is not overwritten")
    if not json.loads((RESULTS / "check_fold0.json").read_text())["equal"]["trees"]:
        raise SystemExit("run check first")
    meta, features = C.champion()
    folds_doc = json.loads((OUT / "folds.json").read_text())
    molecules = set(folds_doc["fold"])
    if len(molecules) != 609:
        raise SystemExit(f"{len(molecules)} dev molecules, not 609")
    from rankers import realistic as R
    if not R.dev_mask(np.array(sorted(molecules))).all():
        raise SystemExit("a final-slice molecule among the training molecules")
    aug = augmented(molecules)
    fitted, weights, params = train(aug)
    weight = dict(X.LAST)
    tier1 = {"plain_molecules": len(molecules), "regrouped_molecules": int(len(set(aug.retier.frame.molecule_id) & molecules))}
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    model = export_xgb(fitted.model, features, {
        "scorers": list(Q.SCORERS), "setting": meta["setting"], "rounds": ROUNDS, "rounds_fixed": True, "threads": THREADS,
        "objective": "rank:ndcg", "weighting": "2:1", "variant": "A", "keep_ids": meta["keep_ids"], "git_commit": commit,
        "trained_on": "tier 2 plus the 609 GLACIER-clean would-be A and B tier-1 dev molecules (rankers/gap_final/fit.py; "
                      "gap-crossfit2's recipe with no fold held out)",
        "dev_reading": "none: the training rows hold the dev molecules; results/gap/crossfit2 is the estimate, the final slice the only clean tier-1 read",
        "retier_train": "resample", "retier_weight_share": SHARE, "regrouped_query_weight": weight["regrouped_query_weight"],
        "top": meta["top"], "max_rounds": meta["max_rounds"], "plain_validation": meta["plain_validation"]})
    matrix = aug.matrix(features)
    if not np.allclose(TreeModel(model).raw(matrix), fitted.raw(matrix), atol=1e-5, rtol=0):
        raise SystemExit("exported model differs from the fitted booster")
    MODEL.write_text(json.dumps(model) + "\n")
    gain = fitted.model.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    p, r = aug.plain, aug.retier
    record = {"what": "gap-final fit (rankers/gap_final/fit.py fit): gap-crossfit2's recipe on tier 2 plus all 609 dev molecules",
              "model": str(MODEL.relative_to(ROOT)), "model_sha256": sha256(MODEL), "model_md5": hashlib.md5(MODEL.read_bytes()).hexdigest(),
              "git_commit": commit, "rounds": ROUNDS, "threads": THREADS, "seed": params["seed"], "parameters": {k: v for k, v in params.items()},
              "features": len(features), "n_trees": model["n_trees"],
              "rows": {"plain": int(p.n), "regrouped": int(r.n)},
              "molecules": {"plain": int(len(p.ids)), "regrouped": int(len(r.ids)), "tier1_plain": tier1["plain_molecules"],
                            "tier1_regrouped": tier1["regrouped_molecules"]},
              "weight": weight, "query_weight_values": sorted({round(float(w), 6) for w in weights}),
              "gain_share": {c: round(gain[c] / total, 5) for c in sorted(gain, key=gain.get, reverse=True)[:25]},
              "champion_model_md5": hashlib.md5((ROOT / "predict" / "rerank_model_combined3_regroup_top300_poolstruct.json").read_bytes()).hexdigest(),
              "frames_record": {k: folds_doc[k] for k in ("rows", "molecules", "checks")},
              "seconds": round(time.time() - t0, 1)}
    atomic_json(RESULTS / "fit.json", record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("frames_record", "parameters")}, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("prep", "check", "fit"):
        sub.add_parser(name)
    a = ap.parse_args()
    {"prep": prep, "check": check, "fit": fit}[a.command](a)


if __name__ == "__main__":
    main()
