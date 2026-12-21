"""`p2_full_top4`: the full three-source table with de novo rows capped at the 4 highest `log_p_editor` per episode
(coordinator #262; CPU, 0 CU). Ranked by the generator's own log-probability only (no label), ties by slot.

The cut is made on the scored table, so every kept row keeps its scores. AnaCross potentials were computed with the
full de novo set in each context (label-free); disclosed in the README.

    .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/make_top4.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from pipeline.c3_placer import episodes as EP  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"
TOP = 4
TAG = "p2_full_top4"


def cap(c: pd.DataFrame) -> pd.DataFrame:
    d = c[c["source"] == "denovo"].sort_values(["episode_id", "log_p_editor", "slot"], ascending=[True, False, True],
                                               kind="stable")
    keep = d.groupby("episode_id").head(TOP)
    out = pd.concat([c[c["source"] != "denovo"], keep]).sort_values(["episode_id", "slot"], kind="stable")
    out = out.copy()
    out["slot"] = out.groupby("episode_id").cumcount()
    return out.reset_index(drop=True)


def main() -> int:
    q = pd.read_parquet(OUT_DIR / "queries_p2_full.parquet")
    raw = pd.read_parquet(OUT_DIR / "cands_p2_full.parquet")
    raw, _ = EP.check_source_symmetry(q, raw)
    sc = pd.read_parquet(OUT_DIR / "cands_p2_full_scored.parquet")
    sc = sc.drop(columns=[x for x in ("_cond",) if x in sc.columns])
    s4 = cap(sc)
    ids = set(zip(s4["episode_id"], s4["key"]))
    r4 = raw[[(e, k) in ids for e, k in zip(raw["episode_id"], raw["key"])]].sort_values(["episode_id", "slot"],
                                                                                         kind="stable").copy()
    r4["slot"] = r4.groupby("episode_id").cumcount()
    a = r4[["episode_id", "slot", "key", "source", "is_truth"]].reset_index(drop=True)
    b = s4[["episode_id", "slot", "key", "source", "is_truth"]].reset_index(drop=True)
    if not a.equals(b):
        raise SystemExit("the raw and scored top-4 tables differ")
    q4 = EP.refresh_query_counts(q, r4)
    q4.to_parquet(OUT_DIR / f"queries_{TAG}.parquet", index=False)
    r4.to_parquet(OUT_DIR / f"cands_{TAG}.parquet", index=False)
    s4.to_parquet(OUT_DIR / f"cands_{TAG}_scored.parquet", index=False)
    audit = EP.leakage_audit(q4, s4)
    cond = q4["episode_id"].str.rsplit(":", n=1).str[-1]
    dn = s4[s4["source"] == "denovo"]
    rec = {"top": TOP, "rows": int(len(s4)), "denovo_rows": int(len(dn)), "rows_by_source": s4["source"].value_counts().to_dict(),
           "denovo_answer_episodes_by_condition": {k: int(v) for k, v in
                                                   dn[dn["is_truth"].astype(bool)].assign(
                                                       c=dn["episode_id"].str.rsplit(":", n=1).str[-1]
                                                   ).groupby("c")["episode_id"].nunique().items()},
           "truth_in_novel_by_condition": {k: int(v) for k, v in q4.groupby(cond)["truth_in_novel"].sum().items()},
           "leakage_violations": audit["violations"]}
    (HERE / "top4_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec))
    return 0 if audit["violations"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
