"""The second iteration's scorers against frag3's recorded tables (results/rankers/frag3/README.md, "Second iteration"):
on the `--limit` tables of rankers/score.py (tier 1, S4's first 300, class2 and class1, the first N molecules), frag3's
columns after the RDA split equal its first-iteration table, frag3r's equal frag3's 17 plus frag2's loss_nb, rank and gap,
and frag3a's pairwise columns equal frag3's.

  .venv/bin/python -I rankers/frag3/check_selections.py --limit 40 --out results/rankers/frag3/selections_check.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import dump, git_commit, score_path  # noqa: E402

K = ["condition", "molecule_id", "candidate_key"]


def same(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a, np.float64), np.asarray(b, np.float64), equal_nan=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    full = pd.read_parquet(score_path("frag3", 1, top=300))
    f2 = pd.read_parquet(score_path("frag2", 1, top=300), columns=K + ["frag2_loss_nb", "frag2_loss_nb_rank", "frag2_loss_nb_gap"])
    new = {s: pd.read_parquet(score_path(s, 1, limit=a.limit, top=300)) for s in ("frag3", "frag3r", "frag3a")}
    m3 = new["frag3"].merge(full, on=K, suffixes=("", "_first"))
    r = new["frag3r"].merge(full, on=K).merge(f2, on=K)
    x = new["frag3a"].merge(full, on=K)
    doc = {"git_commit": git_commit(), "limit": a.limit, "rows": {s: len(d) for s, d in new.items()},
           "frag3_equals_first_iteration": {c: same(m3[c], m3[c + "_first"]) for c in new["frag3"].columns if c.startswith("frag3_")},
           "frag3r_equals_frag3": {c: same(r["frag3r_" + c[6:]], r[c]) for c in full.columns if c.startswith("frag3_")},
           "frag3r_loss_equals_frag2": {c: same(r["frag3r_" + c[6:]], r[c]) for c in ("frag2_loss_nb", "frag2_loss_nb_rank", "frag2_loss_nb_gap")},
           "frag3a_pairs_equal_frag3": {c: same(x["frag3a_" + c], x["frag3_" + c]) for c in ("pair_nb", "pair_nb_rank", "pair_nb_gap", "pair_loss")},
           "frag3a_rda": {c: {"non_nan": int(x[c].notna().sum()), "positive": int((x[c] > 0).sum()), "max": round(float(x[c].max()), 4)}
                          for c in ("frag3a_rda_explained", "frag3a_rda_precision", "frag3a_rda_cover")}}
    doc["pass"] = all(all(v.values()) for k, v in doc.items() if k.endswith(("_iteration", "_frag3", "_frag2")))
    dump(doc, Path(a.out))
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
