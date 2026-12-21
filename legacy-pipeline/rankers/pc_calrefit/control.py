"""pc-calrefit's procedure check: the fit of rankers/pc_calrefit/calrefit.py fold, run over gap-crossfit2's own frames
(its build directory, read only: uncalibrated tier-1 rows), must reproduce gap-crossfit2's fold model, so that the two
arms differ by the calibrated rows only. Nothing here is read on the dev molecules.

  python -I rankers/pc_calrefit/control.py 0     # fit fold 0 over crossfit2's frames; build/pc_calrefit/control_fold0.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from rankers.pc_calrefit import calrefit as R  # noqa: E402


def main() -> None:
    import xgboost as xgb
    import benchmark.merge_rerank as mr
    from labtools.artifacts import atomic_json, file_hash
    from labtools.stages.stack_fit import legacy_settings
    from predict.rerank import TreeModel, export_xgb
    k = int(sys.argv[1])
    t0 = time.time()
    R.X.OUT = R.XB  # crossfit2's folds.json and frames, as its own fold fits read them
    R.C.OUT = R.XB
    meta, features = R.C.champion()
    aug = R.X.augmented(k)
    with legacy_settings(meta["max_rounds"], R.C.THREADS):  # the fit section of calrefit.fold, unchanged
        tr = aug.trained
        params = {"objective": "rank:ndcg", "eval_metric": mr.METRIC["rank:ndcg"][0], **mr.XGB_FIXED, **meta["setting"]}
        w = aug.weights(2.0)
        d, _ = mr.dmatrix(aug.matrix(features)[tr], aug.y[tr].astype(int), w[tr], aug.group[tr], "rank:ndcg", features)
        fitted = mr.Fitted(xgb.train(params, d, R.C.ROUNDS), features)
    model = export_xgb(fitted.model, features, {"rounds": R.C.ROUNDS})
    theirs = json.loads((R.XB / f"fold{k}/model.json").read_text())
    X = aug.matrix(features)
    diff = float(np.abs(TreeModel(model).raw(X) - TreeModel(theirs).raw(X)).max())
    same_trees = [t == u for t, u in zip(model["trees"], theirs["trees"])]
    doc = {"what": "pc-calrefit procedure check (rankers/pc_calrefit/control.py): calrefit's fit over crossfit2's frames against crossfit2's fold model",
           "fold": k, "crossfit2_model": str(R.XB / f"fold{k}/model.json"), "crossfit2_model_sha256": file_hash(R.XB / f"fold{k}/model.json"),
           "trees": [len(model["trees"]), len(theirs["trees"])], "identical_trees": int(sum(same_trees)),
           "first_differing_tree": next((i for i, s in enumerate(same_trees) if not s), None),
           "max_abs_margin_difference_on_training_rows": diff, "rows": int(aug.n), "seconds": round(time.time() - t0, 1)}
    atomic_json(R.OUT / f"control_fold{k}.json", doc)
    print(json.dumps(doc, indent=1), flush=True)


if __name__ == "__main__":
    main()
