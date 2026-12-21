"""gap-bag: the scoring time of the base model (720 trees) and the five-seed bag (3,600 trees) on the same matrix.

The matrix is the rows the quick screen reads from the three dev tables (class1 and class2 rows of the GLACIER-clean
dev molecules; the final slice is excluded exactly as the suite does), with the model's 92 features in its order.
`predict.rerank.TreeModel(...).raw` is timed for both models: one warm-up call (numba's compilation), then REPEATS
calls; the minimum and the median are recorded. The walk is single-threaded. No answers are read (features only).

  python -I rankers/gap_bag/serve_time.py --bag build/quickscreen/bag5 --out results/gap/bag/serve_time.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
BASE = INPUT / "build/quickscreen/base"
KEY = ["condition", "molecule_id", "candidate_key"]
REPEATS = 5


def matrix(features: list[str]) -> tuple[np.ndarray, dict]:
    from labtools.evaluate import ids_file
    suite = json.loads((ROOT / "suites/dev-v2-top300.json").read_text())
    frozen = json.loads((INPUT / suite["frozen"]).read_text())["molecules"]
    ids = (set(frozen) - ids_file(INPUT / suite["exclude"])) & ids_file(INPUT / "build/rankers/regroup/dev_glacier_clean.txt")
    parts, rows = [], {}
    for variant, path in suite["tables"].items():
        scores = pd.read_parquet(BASE / "tables" / f"{variant}.parquet")  # the four scorers' columns of the screen's rows
        have = [c for c in features if c in scores.columns]
        df = pd.read_parquet(INPUT / path, columns=KEY + [c for c in features if c not in have])
        for f in (df, scores):
            for c in KEY:
                f[c] = f[c].astype(str)
        df = df[df.molecule_id.isin(ids) & df.condition.isin(["class1", "class2"])]
        df = df.merge(scores[KEY + have], on=KEY, how="inner", validate="one_to_one", sort=False)
        rows[variant] = len(df)
        parts.append(df[features].to_numpy(np.float64))
    return np.concatenate(parts), rows


def timed(model, X: np.ndarray) -> tuple[dict, np.ndarray]:
    out = model.raw(X)  # warm-up: the compiled walk is built (or read from its cache) here
    seconds = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        out = model.raw(X)
        seconds.append(time.perf_counter() - t)
    return {"trees": len(model.trees), "seconds_min": round(min(seconds), 3), "seconds_median": round(float(np.median(seconds)), 3),
            "seconds_all": [round(s, 3) for s in seconds], "microseconds_per_row_min": round(1e6 * min(seconds) / len(X), 3)}, out


def main() -> None:
    from predict.rerank import TreeModel, _tree_kernel
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bag", required=True, help="the bag's fit directory")
    ap.add_argument("--out", required=True, help="the JSON record to write (must not exist)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    base = TreeModel.read(BASE / "model.json")
    bag = TreeModel.read(Path(a.bag) / "model.json")
    if base.features != bag.features:
        raise SystemExit("the two models read different features")
    X, rows = matrix(list(base.features))
    tb, sb = timed(base, X)
    tg, sg = timed(bag, X)
    doc = {"what": "TreeModel.raw on the quick screen's dev rows (rankers/gap_bag/serve_time.py)",
           "rows": rows, "rows_total": int(len(X)), "features": int(X.shape[1]), "repeats": REPEATS,
           "compiled_walk": _tree_kernel() is not None, "threads": 1, "cpus_allowed": len(os.sched_getaffinity(0)),
           "base": {"model": str(BASE / "model.json"), **tb}, "bag": {"model": str(Path(a.bag).resolve() / "model.json"), **tg},
           "ratio_min": round(tg["seconds_min"] / tb["seconds_min"], 2),
           "score_correlation": round(float(np.corrcoef(sb, sg)[0, 1]), 5)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
