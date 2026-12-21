"""The committed summary of an oracle file (rankers/class3/oracle.py): results/rankers/class3/oracle_t{tier}.json, the
reach overall and per would-be group (tier 1), the candidates per molecule, and the edit combinations that reach answers.

  .venv/bin/python -I rankers/class3/oracle_summary.py --tier 2
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from rankers.class3.common import BUILD, RESULTS  # noqa: E402
from rankers.class3.oracle import MAX_RELATIVES, MIN_TANIMOTO  # noqa: E402


def summary(d: pd.DataFrame) -> dict:
    c = collections.Counter(x for e in d["edits"].dropna() for x in json.loads(e))
    fam = collections.Counter()
    for e in d["edits"].dropna():
        fam.update({"single edit" if any(" + " not in x for x in json.loads(e)) else "pair only"})
    return {"molecules": len(d), "reached": int(d["reached"].sum()), "reached_share": round(float(d["reached"].mean()), 4),
            "reached_by_a_single_edit": int(d["single_edit"].sum()), "without_a_relative": int((d["n_relatives"] == 0).sum()),
            "candidates_per_molecule": {k: round(float(v), 1) for k, v in d["n_candidates"].describe(percentiles=[0.5, 0.9]).items()},
            "seconds_per_molecule": round(float(d["seconds"].mean()), 3), "reaching_combinations_top": dict(c.most_common(25))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, required=True)
    args = ap.parse_args()
    path = BUILD / f"oracle_t{args.tier}.parquet"
    d = pd.read_parquet(path)
    doc = {"file": str(path.relative_to(ROOT)), "md5": hashlib.md5(path.read_bytes()).hexdigest(), "min_tanimoto": MIN_TANIMOTO,
           "max_relatives": MAX_RELATIVES, "edits_md5": hashlib.md5((ROOT / "predict" / "class3" / "edits.json").read_bytes()).hexdigest(),
           "all": summary(d)}
    if args.tier == 1:
        from rankers.common import answers
        wb = answers(1)["would_be"]
        d["would_be"] = d["molecule_id"].astype(str).map(wb)
        doc["by_would_be"] = {g: summary(d[d["would_be"] == g]) for g in ("3", "A", "B")}
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"oracle_t{args.tier}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["all"])[:400])


if __name__ == "__main__":
    main()
