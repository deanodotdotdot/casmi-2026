"""ICEBERG and GLACIER alone on the tier-1 tables (results/rankers/iceberg/alone.json; information, no rule): on the
GLACIER-clean dev molecules (build/rankers/regroup/dev_glacier_clean.txt, the final slice excluded) of the `_top300`
class-2 tables (plain, would-be A and would-be B, and the regrouped would-be-B table with the counts kept), every molecule
whose answer ICEBERG simulated and that has at least one simulated same-composition rival: the answer's within-group AUC
and top-1 rate among the candidates both simulators scored (ICEBERG's G = 40 inside GLACIER's 100), by iceberg_cos,
glacier_cos and their mean; and the two cosines' correlation over those rows.

  .venv/bin/python -I rankers/iceberg/alone.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BUILD, RESULTS, candidate_table, dump, git_commit, log, read_ids  # noqa: E402

KEYS = ["condition", "molecule_id", "candidate_key"]


def reading(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["mean_of_both"] = (df["iceberg_cos"] + df["glacier_cos"]) / 2
    out = {c: {"auc": [], "top1": []} for c in ("iceberg_cos", "glacier_cos", "mean_of_both")}
    rnd, n = [], 0
    for mid, g in df.groupby("molecule_id", sort=True):
        ans = g[g["is_answer"]]
        if ans.empty:
            continue
        a = ans.iloc[0]
        riv = g[(g["composition"] == a["composition"]) & ~g["is_answer"]]
        if riv.empty:
            continue
        n += 1
        rnd.append(1 / (1 + len(riv)))
        for c in out:
            v, r = a[c], riv[c].to_numpy()
            out[c]["auc"].append(float(np.mean((v > r) + 0.5 * (v == r))))
            out[c]["top1"].append(float(v > r.max()))
    res = {c: {"auc": round(float(np.mean(d["auc"])), 4), "top1": round(float(np.mean(d["top1"])), 4)} for c, d in out.items()} if n else {}
    return {"molecules": n, "random_top1": round(float(np.mean(rnd)), 4) if n else None, **res,
            "correlation_iceberg_glacier": round(float(np.corrcoef(df["iceberg_cos"], df["glacier_cos"])[0, 1]), 4) if len(df) > 2 else None,
            "rows": int(len(df))}


def table(retier: bool) -> pd.DataFrame:
    t = candidate_table(1, retier, ["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"], None, 300)
    t = t[t["condition"] == "class2"]
    t["molecule_id"] = t["molecule_id"].astype(str)
    name = "t1_retier_top300" if retier else "t1_top300"
    for s, cols in (("iceberg", ["iceberg_cos"]), ("glacier", ["glacier_cos"])):
        sc = pd.read_parquet(BUILD / s / f"scores_{name}.parquet", columns=KEYS + cols)
        sc["molecule_id"] = sc["molecule_id"].astype(str)
        t = t.merge(sc[sc["condition"] == "class2"], on=KEYS, how="left")
    return t.dropna(subset=["iceberg_cos", "glacier_cos"])


def main() -> None:
    import rankers.realistic as RL
    keep = read_ids(BUILD / "regroup" / "dev_glacier_clean.txt")
    doc = {"git_commit": git_commit(), "set": RL.DEV_NOTE, "keep_ids": "build/rankers/regroup/dev_glacier_clean.txt", "readings": {}}
    plain = table(False)
    ids = np.array(sorted(plain["molecule_id"].unique()))
    g = RL.group_masks(ids)
    ok = RL.dev_mask(ids) & np.isin(ids, list(keep))
    for name in ("would-be A", "would-be B"):
        sel = set(ids[ok & g[name]])
        doc["readings"][f"plain, {name}"] = reading(plain[plain["molecule_id"].isin(sel)])
    reg = table(True)
    rids = np.array(sorted(reg["molecule_id"].unique()))
    rsel = set(rids[RL.dev_mask(rids) & np.isin(rids, list(keep))])
    doc["readings"]["regrouped would-be B (counts kept)"] = reading(reg[reg["molecule_id"].isin(rsel)])
    for k, v in doc["readings"].items():
        log(f"{k}: {v}")
    dump(doc, RESULTS / "iceberg" / "alone.json")


if __name__ == "__main__":
    main()
