"""Compare the champion's GLACIER tables recomputed on the remote with the laptop-built ones.

Run from the checkout: .venv/bin/python -I results/bootstrap/glacier_tables_compare.py OUTPUT.json
Checks each new sidecar against its laptop counterpart (rows, molecules, conditions, scope apart from processes and
glacier_sim_cache) and, per table and glacier_* column, measures the share of rows that differ (NaN-aware: a value
differs when exactly one side is NaN, or both are finite and unequal) and the largest absolute difference.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NEW = ROOT / "build/rankers/glacier"
OLD = NEW / "laptop_2026-11-03"
TABLES = ["t1_top300", "t1_retier_top300", "t1_retier_resample_top300", "t2_top300", "t2_retier_resample_top300"]
KEYS = ["condition", "molecule_id", "candidate_key"]
IGNORED_SCOPE = {"processes", "glacier_sim_cache"}


def sidecar_check(old, new):
    out = {}
    for field in ("rows", "molecules", "conditions"):
        out[field] = {"laptop": old[field], "remote": new[field], "same": old[field] == new[field]}
    so = {k: v for k, v in old["scope"].items() if k not in IGNORED_SCOPE}
    sn = {k: v for k, v in new["scope"].items() if k not in IGNORED_SCOPE}
    out["scope"] = {"laptop": old["scope"], "remote": new["scope"], "same_apart_from": sorted(IGNORED_SCOPE),
                    "same": so == sn}
    out["all_same"] = all(v["same"] for v in out.values())
    return out


def compare(table):
    import pandas as pd

    old_meta = json.loads((OLD / f"scores_{table}.json").read_text())
    new_meta = json.loads((NEW / f"scores_{table}.json").read_text())
    a = pd.read_parquet(OLD / f"scores_{table}.parquet")
    b = pd.read_parquet(NEW / f"scores_{table}.parquet")
    cols = [c for c in a.columns if c.startswith("glacier_")]
    assert cols == [c for c in b.columns if c.startswith("glacier_")], "column sets differ"
    a = a.sort_values(KEYS, kind="stable").reset_index(drop=True)
    b = b.sort_values(KEYS, kind="stable").reset_index(drop=True)
    same_keys = len(a) == len(b) and all(a[k].equals(b[k]) for k in KEYS)
    result = {"sidecar": sidecar_check(old_meta, new_meta), "same_row_keys": bool(same_keys),
              "rows": int(len(b)), "columns": {}}
    if not same_keys:
        return result
    for c in cols:
        x = a[c].to_numpy(np.float64)
        y = b[c].to_numpy(np.float64)
        nx, ny = np.isnan(x), np.isnan(y)
        both = ~nx & ~ny
        differ = (nx != ny) | (both & (x != y))
        diff = np.abs(x[both] - y[both])
        result["columns"][c] = {
            "differ_share": round(float(differ.mean()), 6),
            "differ_rows": int(differ.sum()),
            "nan_mismatch_rows": int((nx != ny).sum()),
            "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        }
    return result


def main():
    out = {table: compare(table) for table in TABLES}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({t: {"sidecar_same": r["sidecar"]["all_same"], "keys_same": r["same_row_keys"],
                          "max_differ_share": max((c["differ_share"] for c in r["columns"].values()), default=None)}
                      for t, r in out.items()}, indent=1))


if __name__ == "__main__":
    main()
