"""The record of ICEBERG's score tables (results/rankers/iceberg/score_tables.json): each table's path, md5, rows,
molecules, NaN shares, seconds and simulations from its manifest (rankers/score.py), and a check per table that the
agreement column reproduces GLACIER's own score table: iceberg_cos - iceberg_minus_glacier_cos equals glacier_cos of
build/rankers/glacier/scores_<table>.parquet on every row where both exist (float32 tables, so within 1e-6).

  .venv/bin/python -I rankers/iceberg/tables.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BUILD, RESULTS, dump, git_commit, log  # noqa: E402

TABLES = ("t1_top300", "t1_retier_top300", "t1_retier_resample_top300", "t2_top300", "t2_retier_resample_top300")
KEYS = ["condition", "molecule_id", "candidate_key"]


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    doc = {"git_commit": git_commit(), "tables": {}}
    for t in TABLES:
        p = BUILD / "iceberg" / f"scores_{t}.parquet"
        if not p.exists():
            log(f"{p} missing")
            continue
        man = json.loads(p.with_suffix(".json").read_text())
        df = pd.read_parquet(p)
        g = pd.read_parquet(BUILD / "glacier" / f"scores_{t}.parquet", columns=KEYS + ["glacier_cos"])
        m = df.merge(g, on=KEYS, how="left")
        both = m["iceberg_minus_glacier_cos"].notna()
        implied = m.loc[both, "iceberg_cos"].astype(np.float64) - m.loc[both, "iceberg_minus_glacier_cos"].astype(np.float64)
        dev = float((implied - m.loc[both, "glacier_cos"].astype(np.float64)).abs().max()) if both.any() else 0.0
        miss = int((both & m["glacier_cos"].isna()).sum())
        doc["tables"][t] = {"path": str(p.relative_to(BUILD.parent.parent)), "md5": md5(p), "rows": int(len(df)), "molecules": int(df["molecule_id"].nunique()),
                            "conditions": man["conditions"], "seconds": man["seconds"], "scorer_timing": man.get("scorer_timing"),
                            "scope": man.get("scope"), "nan_share": man["nan_share"], "manifest_git_commit": man["git_commit"],
                            "agreement_with_glacier_table": {"rows_with_both": int(both.sum()), "max_abs_difference": dev, "rows_without_glacier_in_its_table": miss,
                                                             "pass": dev < 1e-6 and miss == 0}}
        log(f"{t}: {len(df):,} rows, md5 {doc['tables'][t]['md5']}, GLACIER agreement {dev:.2e} over {int(both.sum()):,} rows")
    dump(doc, RESULTS / "iceberg" / "score_tables.json")


if __name__ == "__main__":
    main()
