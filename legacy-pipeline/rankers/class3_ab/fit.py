"""The combined channel model: rankers/class3/fit.py's procedure (its PARAMS with nthread 4, ROUNDS, 5 molecule folds with
seed 0, the nested edit prior with inner seed k + 1, the final refit with seed 99 on every row; rankers/class3_simfeat/fit.py's
oof_and_final, the same procedure with a feature list) on tier 2's GLACIER-clean training table (tables.py), with the
features FEATURES (35 columns: the records' "34 channel features"), isdb_only and the five GLACIER columns (41 in all) (predict.class3.channel.ALL_COLUMNS). Exported in the
channel model format (predict.class3.channel.ChannelModel: the tree export with its feature list, the edit prior, and the
document's "features") as predict/class3/channel_ab.json.

  .venv/bin/python -I rankers/class3_ab/fit.py     # predict/class3/channel_ab.json, results/rankers/class3_ab/fit.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_ab import BUILD, RESULTS, ROOT  # noqa: E402

MODEL = ROOT / "predict" / "class3" / "channel_ab.json"
SIMFEAT_FIT = ROOT / "results" / "rankers" / "class3_simfeat" / "fit.json"


def main() -> None:
    from sklearn.metrics import roc_auc_score
    from predict.class3.channel import ALL_COLUMNS, FEATURES, ChannelModel, model_matrix
    from predict.rerank import export_xgb
    from rankers.class3.common import candidates_of
    from rankers.class3.fit import PARAMS, ROUNDS, within_readings
    from rankers.class3_simfeat.fit import oof_and_final, predict, with_prior
    from rankers.common import git_commit
    t0 = time.time()
    feats = tuple(ALL_COLUMNS)
    c3 = pd.read_parquet(BUILD / "cands_t2_class3.parquet")
    p3, b, pr, d, fold = oof_and_final(c3, feats, ROUNDS)
    doc = {"format": "class3-channel-1", "features": list(feats),
           "trees": export_xgb(b, feats, {"label": "ab", "rounds": ROUNDS, "params": PARAMS}), "edit_prior": pr, "edit_prior_default": d,
           "meta": {"label": "ab", "git_commit": git_commit(), "training": "tier 2, GLACIER-clean molecules, class-3 condition (rankers/class3_ab/tables.py)",
                    "rows": len(c3), "molecules": int(c3["molecule_id"].nunique()), "answers": int(c3["is_answer"].sum())}}
    MODEL.write_text(json.dumps(doc) + "\n")
    # the export through the channel's own reader reproduces the booster
    m = ChannelModel.read(MODEL)
    sub = c3.iloc[:3000]
    nb = len(FEATURES)
    X = sub[list(feats[:nb])].to_numpy(np.float64)
    gap = float(np.abs(m.proba(model_matrix(m.features, X, sub["isdb_only"].to_numpy(), sub[list(feats[nb + 1:])].to_numpy()), candidates_of(sub))
                       - predict(b, with_prior(sub, feats, pr, d), feats)).max())
    imp = b.get_score(importance_type="total_gain")
    tot = sum(imp.values()) or 1.0
    share = {k: round(v / tot, 4) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])}
    within = within_readings(c3, p3)
    simfeat = json.loads(SIMFEAT_FIT.read_text())["arms"]["1"]
    rec = {"git_commit": git_commit(), "params": PARAMS, "rounds": ROUNDS, "folds": {"k": 5, "seed": 0, "molecules": len(fold)},
           "features": list(feats), "training": {"table": "build/rankers/class3_ab/cands_t2_class3.parquet", "rows": len(c3),
                                                 "molecules_with_candidates": int(c3["molecule_id"].nunique()),
                                                 "molecules_with_answer": int(c3.loc[c3["is_answer"], "molecule_id"].nunique()),
                                                 "answer_rows": int(c3["is_answer"].sum())},
           "oof_auc": round(float(roc_auc_score(c3["is_answer"], p3)), 4), "oof_within": within,
           "simfeat_arm1": {"oof_auc": simfeat["oof_auc"], "oof_within": simfeat["oof_within"], "source": "results/rankers/class3_simfeat/fit.json"},
           "gain_share": share, "gain_share_glacier": round(sum(v for k, v in share.items() if k.startswith("gl_")), 4),
           "gain_share_isdb_only": share.get("isdb_only", 0.0),
           "export": str(MODEL.relative_to(ROOT)), "export_md5": __import__("hashlib").md5(MODEL.read_bytes()).hexdigest(),
           "export_max_abs_difference": gap, "edit_prior_combinations": len(pr), "edit_prior_default": d, "seconds": round(time.time() - t0, 1)}
    c3[["molecule_id", "smiles", "is_answer"]].assign(p=p3).to_parquet(BUILD / "oof_t2.parquet", index=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "fit.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("training", "oof_auc", "oof_within", "simfeat_arm1", "gain_share_glacier", "gain_share_isdb_only",
                                          "export_max_abs_difference")}, indent=1))


if __name__ == "__main__":
    main()
