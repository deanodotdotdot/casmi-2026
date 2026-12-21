"""The champion's refit procedure (the champion-training recipe's `fit` stage, labtools.stages.stack_fit) run on the
baseline bundle's tier-2 tables, with or without fragbde's columns appended (en-bondcut stage 2,
results/rankers/fragbde/PREREGISTRATION_STAGE2.md).

Copied from en-adduct's rankers/adductfit/refit.py (commit 5d9d3eb, /home/dean/mass-spec-en-adduct; not imported) with
only the candidate arm's names changed: the base arm is that file's base arm unchanged, so that the two worktrees' base
refits can be compared byte for byte.

Why not `lab run` on the recipe: labtools.stages.stack_fit.run refuses this bundle ("ordinary and regrouped actual
populations differ": 17 of the 699 training molecules have no regrouped list, their answer being outside the 300),
while the legacy procedure it reproduces (rankers.regroup.Augmented, which rankers/stack.py trained the champion with)
accepts regrouped molecules that are a subset of the ordinary ones. This module builds the same inputs as the recipe,
calls the adapter's own functions (_training_frame, _oof_matrix, FrameTier, train) and its export unchanged, and drops
only that equality check (the subset is checked instead). Nothing in labtools/ is edited.

  OMP_NUM_THREADS=12 /home/dean/mass-spec/.venv/bin/python -I rankers/fragbde/refit.py --arm base
  OMP_NUM_THREADS=12 /home/dean/mass-spec/.venv/bin/python -I rankers/fragbde/refit.py --arm fragbde

(OMP_NUM_THREADS caps XGBoost's threads below `nthread` in this environment: en-adduct's finding 4. main() refuses to
run unless it equals --threads.) Writes build/rankers/fragbde/fit_<arm>/{model.json, oof.parquet, training.json,
inputs.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

BUNDLE = Path("/home/dean/mass-spec/build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df")
SCORERS = ("frag2", "glacier", "analogue", "poolstruct")
ROOT = Path(__file__).resolve().parent.parent.parent
BLOCKS = ROOT / "build" / "rankers" / "fragbde" / "blocks"


def inputs_for(arm: str) -> dict:
    """The recipe's fit-stage inputs (labtools/recipes/champion.py), as file paths; the fragbde arm adds its tier-2
    blocks and replaces the OOF blocks by frag2's OOF columns joined with fragbde's out-of-fold columns."""
    B = BUNDLE
    inputs = {"candidates": B / "candidates_t2_ordinary/candidates.parquet",
              "retier_candidates": B / "candidates_t2_resampled/candidates.parquet",
              "train_ids": B / "policy/train_ids.txt", "exclude_ids": B / "policy/train_exclude_ids.txt",
              "training_universe": B / "policy/frozen_t2.json"}
    for prefix, variant in (("", "ordinary"), ("retier_", "resampled")):
        for s in SCORERS:
            inputs[f"{prefix}features_{s}"] = B / f"features_t2_{s}_{variant}/features.parquet"
        inputs[f"{prefix}oof_features"] = B / f"features_t2_frag2_oof_{variant}/features.parquet"
        inputs[f"{prefix}oof_provenance"] = B / f"features_t2_frag2_oof_{variant}/provenance.json"
        if arm == "fragbde":
            inputs[f"{prefix}features_fragbde"] = BLOCKS / f"features_t2_{variant}.parquet"
            inputs[f"{prefix}oof_features"] = BLOCKS / f"oof_t2_{variant}.parquet"
            inputs[f"{prefix}oof_provenance"] = BLOCKS / f"oof_t2_{variant}_provenance.json"
    return {k: str(v) for k, v in inputs.items()}


def parameters(arm: str, threads: int) -> dict:
    """The recipe's fit parameters (labtools/recipes/champion.py) from the bundle's model meta; the fragbde arm
    appends fragbde's columns to the features and to the fitted ones (every column depends on the fitted energies),
    and the scorer."""
    from predict.scorers import load
    model = json.loads((BUNDLE / "model/model.json").read_text())
    meta = model["meta"]
    p = {"features": list(model["features"]), "fitted_features": list(load("frag2").columns), "max_rounds": meta["max_rounds"],
         "top": meta["top"], "setting": meta["setting"], "threads": threads, "folds": 5, "retier_train": "resample",
         "retier_weight_share": meta["retier_weight_share"], "plain_validation": meta["plain_validation"], "scorers": list(SCORERS)}
    if arm == "fragbde":
        cols = list(load("fragbde").columns)
        p["features"] += cols
        p["fitted_features"] += cols
        p["scorers"] = list(SCORERS) + ["fragbde"]
    return p


def run(arm: str, threads: int, out: Path) -> None:
    from labtools.artifacts import atomic_json, file_hash
    from labtools.stages.common import KEY, ids
    from labtools.stages.stack_fit import FrameTier, _oof_matrix, _training_frame, train
    from predict.rerank import TreeModel, export_xgb
    import pandas as pd
    t0 = time.time()
    inputs, p = inputs_for(arm), parameters(arm, threads)
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / "inputs.json", {"arm": arm, "parameters": p,
                                      "inputs": {k: {"path": v, "sha256": file_hash(v)} for k, v in inputs.items()}})
    features, fitted = p["features"], p["fitted_features"]
    allowed, forbidden = ids(inputs["train_ids"]), ids(inputs["exclude_ids"])
    frame = _training_frame(inputs, allowed, forbidden, p["top"])
    rframe = _training_frame(inputs, allowed, forbidden, p["top"], True)
    for f in (frame, rframe):
        if np.isinf(f[features].to_numpy(float)).any():
            raise ValueError("infinite training feature values")
    if not set(rframe.molecule_id) <= set(frame.molecule_id):
        raise ValueError("regrouped molecules outside the ordinary rows")
    plain = FrameTier(frame, set(frame.molecule_id), features, _oof_matrix(inputs, frame, features, fitted))
    retier = FrameTier(rframe, set(rframe.molecule_id), features, _oof_matrix(inputs, rframe, features, fitted, True))
    print(f"[{time.strftime('%H:%M:%S')}] {arm}: {plain.n} ordinary rows of {len(plain.ids)} molecules, "
          f"{retier.n} regrouped rows of {len(retier.ids)}; {len(features)} features; threads {threads}", flush=True)
    fitted_model, margins, fold_column, record, train_tier = train(plain, retier, p)
    meta = {"top": p["top"], "table_tag": None, "rounds": record["rounds"], "setting": p["setting"], "objective": "rank:ndcg",
            "weighting": "2:1", "variant": "A",
            "trained_on": "tier 2 (labtools.stages.stack_fit.train via rankers/fragbde/refit.py; regrouped subset allowed)",
            "retier_train": "resample", "retier_weight_share": p["retier_weight_share"], "max_rounds": p["max_rounds"],
            "plain_validation": p["plain_validation"], "scorers": p["scorers"], "stage_training": record}
    model = export_xgb(fitted_model.model, features, meta)
    matrix = train_tier.matrix(features)
    if not np.allclose(TreeModel(model).raw(matrix), fitted_model.raw(matrix), atol=1e-5, rtol=0):
        raise ValueError("exported model differs from fitted booster")
    atomic_json(out / "model.json", model)
    o = frame[KEY].assign(table="ordinary")
    o = pd.concat([o, rframe[KEY].assign(table="resample")], ignore_index=True)
    o["fold"], o["margin"] = fold_column, margins
    if not np.isfinite(margins).all() or (fold_column < 0).any():
        raise ValueError("incomplete OOF predictions")
    o.to_parquet(out / "oof.parquet", index=False)
    gain = fitted_model.model.get_score(importance_type="total_gain")  # the refit's booster: feature name or f<i> -> total gain
    record["total_gain"] = {(features[int(k[1:])] if k not in features and k[1:].isdigit() else k): float(v) for k, v in gain.items()}
    record["seconds"] = round(time.time() - t0, 1)
    atomic_json(out / "training.json", record)
    print(f"[{time.strftime('%H:%M:%S')}] {arm}: rounds {record['rounds']}, {record['seconds']} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", choices=("base", "fragbde"), required=True)
    ap.add_argument("--threads", type=int, default=12, help="XGBoost threads: the recipe's 12 (a numeric, pinned for both arms)")
    a = ap.parse_args()
    import os
    if os.environ.get("OMP_NUM_THREADS") != str(a.threads):
        raise SystemExit(f"OMP_NUM_THREADS is {os.environ.get('OMP_NUM_THREADS')!r}: set it to {a.threads} (it caps XGBoost's threads)")
    run(a.arm, a.threads, ROOT / "build" / "rankers" / "fragbde" / f"fit_{a.arm}")


if __name__ == "__main__":
    main()
