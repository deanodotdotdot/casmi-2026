"""gap-npdoc: how the answer stands under the documentation columns alone, per query slice (a diagnostic, no fit).

On the tier-1 ordinary table's class-2 lists of the would-be-A dev molecules (the kept set of build.py; the final slice
is never loaded: every file is read through a filter on the kept ids), per slice (np, gnps): the share of answers and
of rival rows COCONUT holds, and how often the answer is strictly the list's top by `coco_doc`, by `pop_public`
(substance + PubMed counts) and by our `pop`. Each row carries its own values (the ordinary table has no donor rule).
`is_answer` is used only to say which row of a list is the answer. No metric-key deduplication: a diagnostic.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/gap_npdoc/membership.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
KEEP = ROOT / "build/gap_npdoc/dev_all_nofinal.txt"
BLOCKS = ROOT / "build/gap_npdoc/blocks"
OUT = ROOT / "results/gap/npdoc/membership.json"
KEY = ["condition", "molecule_id", "candidate_key"]


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: completed evidence is never overwritten")
    keep = sorted(line.strip() for line in KEEP.read_text().splitlines() if line.strip() and not line.startswith("#"))
    by_id = [("molecule_id", "in", keep)]
    df = pd.read_parquet(INPUT / "build/merge/rerank_t1_top300.parquet", columns=KEY + ["is_answer", "pop"],
                         filters=[("condition", "in", ["class2"])] + by_id)
    for c in KEY:
        df[c] = df[c].astype(str)
    for arm, cols in (("coco", ["coco_in", "coco_doc"]), ("sid", ["pop_public"])):
        b = pd.read_parquet(BLOCKS / arm / "t1_ordinary.parquet", columns=KEY + cols)
        for c in KEY:
            b[c] = b[c].astype(str)
        df = df.merge(b, on=KEY, how="left", validate="one_to_one")
    if df[["coco_in", "coco_doc"]].isna().any().any():
        raise SystemExit("rows without a COCONUT block row")
    wb = pd.read_parquet(INPUT / "build/merge/features_t1_AB.parquet", columns=["molecule_id", "would_be"], filters=by_id).drop_duplicates("molecule_id")
    sl = pd.read_parquet(INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "slice"], filters=by_id)
    df["would_be"] = df["molecule_id"].map(dict(zip(wb.molecule_id.astype(str), wb.would_be.astype(str))))
    df["slice"] = df["molecule_id"].map(dict(zip(sl.molecule_id.astype(str), sl["slice"].astype(str))))
    df = df[df.would_be == "A"]
    doc = {"what": "gap-npdoc diagnostic (rankers/gap_npdoc/membership.py): tier-1 ordinary table, class-2 lists of the would-be-A "
                   "dev molecules of the kept set, per slice; every row its own values; a missing pop_public orders as 0; "
                   "'top' = the answer's value is strictly above every other row's, over the lists that hold the answer",
           "slices": {}}
    for name in ("np", "gnps"):
        s = df[df["slice"] == name]
        ans, riv = s[s.is_answer], s[~s.is_answer]
        has = set(ans.molecule_id)
        row = {"lists": int(s.molecule_id.nunique()), "lists_with_the_answer": len(has),
               "median_rows_per_list": float(s.groupby("molecule_id").size().median()),
               "answers_in_coconut": round(float(ans.groupby("molecule_id")["coco_in"].max().mean()), 4),
               "rival_rows_in_coconut": round(float(riv["coco_in"].mean()), 4),
               "median_rivals_in_coconut_per_list": float(riv.groupby("molecule_id")["coco_in"].sum().reindex(sorted(has)).fillna(0).median())}
        for col in ("coco_doc", "pop_public", "pop"):
            a = ans.assign(v=ans[col].fillna(0.0)).groupby("molecule_id")["v"].max()
            r = riv.assign(v=riv[col].fillna(0.0)).groupby("molecule_id")["v"].max().reindex(a.index).fillna(-np.inf)
            row[f"answer_strictly_top_by_{col}"] = round(float((a > r).mean()), 4)
            row[f"answer_top_or_tied_by_{col}"] = round(float((a >= r).mean()), 4)
        doc["slices"][name] = row
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["slices"], indent=1))


if __name__ == "__main__":
    main()
