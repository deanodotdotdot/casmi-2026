"""The generator's yield and cost (results/rankers/class3/README.md, "Yield and cost"): per table (tier and mask), the
molecules with candidates and with the answer among them (tier 1: over the dev set only), the candidates per molecule, and per edit combination the
candidates it makes and the answers among them (an answer counts for every combination of its provenance); the tables'
seconds per molecule (rankers/class3/table.py's records: worker seconds of generation and features, the ranker's
structure encoder in the main process) and the Kaggle projection (the brief's factor 6, 400 molecules).

  .venv/bin/python -I rankers/class3/yields.py      # results/rankers/class3/yields.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from rankers.class3.common import BUILD, RESULTS  # noqa: E402

TABLES = ("cands_t2_class3", "cands_t2_class1", "cands_t1_class3", "cands_t1_class1", "cands_casmi_served")
KAGGLE_FACTOR, KAGGLE_MOLECULES = 6, 400


def one(stem: str, groups: dict | None = None, keep: set | None = None) -> dict:
    """One table's yields; `keep` restricts the molecules (tier 1: the dev set, the final slice never read)."""
    t = pd.read_parquet(BUILD / f"{stem}.parquet", columns=["molecule_id", "combos", "is_answer"])
    if keep is not None:
        t = t[t["molecule_id"].astype(str).isin(keep)]
    rec = json.loads((BUILD / f"{stem}.json").read_text())
    n = collections.Counter()
    h = collections.Counter()
    for cs, y in zip(t["combos"], t["is_answer"]):
        for c in json.loads(cs):
            n[c] += 1
            h[c] += int(y)
    per = t.groupby("molecule_id").size()
    out = {"molecules": rec["molecules"] if keep is None else len(keep), "with_candidates": int(per.size), "with_answer": int(t.loc[t["is_answer"], "molecule_id"].nunique()),
           "candidates_per_molecule": {"median": float(per.median()), "p90": float(per.quantile(0.9)), "max": int(per.max())},
           "by_combination": {c: {"candidates": n[c], "answers": h[c]} for c, _ in sorted(n.items(), key=lambda kv: (-h[kv[0]], -kv[1]))[:40]},
           "seconds": rec["seconds"]}
    s = rec["seconds"]
    per_mol = (s["generation_worker"] + s["features_worker"] + s["ranker"] + s["inchikeys"]) / max(rec["molecules"], 1)
    out["laptop_seconds_per_molecule"] = round(per_mol, 3)
    out["kaggle_projection_s"] = round(per_mol * KAGGLE_FACTOR * KAGGLE_MOLECULES, 0)
    if groups:
        ids = set(t["molecule_id"].astype(str))
        ans = set(t.loc[t["is_answer"], "molecule_id"].astype(str))
        out["by_group"] = {g: {"molecules": len(m), "with_candidates": len(m & ids), "with_answer": len(m & ans)} for g, m in groups.items()}
    return out


def main() -> None:
    import rankers.realistic as RL
    from rankers.common import answers, git_commit
    a = answers(1)
    dev = {m for m, d in zip(a.index.astype(str), RL.dev_mask(list(a.index.astype(str)))) if d}
    g1 = {f"dev, would-be {w}": {m for m in dev if a.at[m, "would_be"] == w} for w in ("3", "A", "B")}
    doc = {"git_commit": git_commit(), "tables": {}}
    for stem in TABLES:
        if (BUILD / f"{stem}.parquet").exists():
            doc["tables"][stem] = one(stem, g1 if stem.startswith("cands_t1") else None, dev if stem.startswith("cands_t1") else None)
    (RESULTS / "yields.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("molecules", "with_candidates", "with_answer", "laptop_seconds_per_molecule")} for k, v in doc["tables"].items()}))


if __name__ == "__main__":
    main()
