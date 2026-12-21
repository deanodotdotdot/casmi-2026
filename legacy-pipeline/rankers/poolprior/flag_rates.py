"""Why the evidence columns lose on the documented molecules (results/rankers/poolprior/README.md): the rate of each
pool flag among the class-2 answers and the decoys of the trees' training tier (tier 2's 699 GLACIER-clean molecules,
S4's first 300) against tier 1's dev would-be-A molecules, and the median NP-likeness of answers, tier-A decoys and
tier-B decoys on both.

  .venv/bin/python -I rankers/poolprior/flag_rates.py --out results/rankers/poolprior/flag_rates.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import pandas as pd  # noqa: E402

from rankers.common import BUILD, MERGE_BUILD, answers, dump, git_commit, read_ids  # noqa: E402

FLAGS = ("poolprior_in_coconut", "poolprior_in_taxonomy", "poolprior_in_pubchemlite", "poolprior_in_chebi", "poolprior_in_norman", "poolprior_taxa_src")
CLEAN = BUILD / "regroup" / "dev_glacier_clean.txt"


def rates(tier: int, molecules: set) -> dict:
    name = f"t{tier}_top300"
    t = pd.read_parquet(MERGE_BUILD / f"rerank_{name}.parquet", columns=["condition", "molecule_id", "candidate_key", "is_answer", "tier_b"])
    t["molecule_id"] = t["molecule_id"].astype(str)
    s = pd.read_parquet(BUILD / "poolprior" / f"scores_{name}.parquet", columns=["condition", "molecule_id", "candidate_key", "poolprior_np", *FLAGS])
    s["molecule_id"] = s["molecule_id"].astype(str)
    df = t.merge(s, on=["condition", "molecule_id", "candidate_key"])
    df = df[(df["condition"] == "class2") & df["molecule_id"].isin(molecules)]
    ans, dec = df[df["is_answer"]], df[~df["is_answer"]]
    deca, decb = dec[dec["tier_b"] == 0], dec[dec["tier_b"] == 1]
    out = {"molecules": int(df["molecule_id"].nunique()), "answer_rows": len(ans), "decoy_rows": len(dec), "tier_a_decoy_rows": len(deca),
           "answer_tier_b_share": round(float(ans["tier_b"].mean()), 4)}
    for c in FLAGS:
        key = c[len("poolprior_"):]
        f = (lambda x: float((x > 0).mean())) if key == "taxa_src" else (lambda x: float(x.mean()))
        out[key] = {"answers": round(f(ans[c]), 4), "decoys": round(f(dec[c]), 4), "tier_a_decoys": round(f(deca[c]), 4)}
    out["np_median"] = {"answers": round(float(ans["poolprior_np"].median()), 3), "tier_a_decoys": round(float(deca["poolprior_np"].median()), 3),
                        "tier_b_decoys": round(float(decb["poolprior_np"].median()), 3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = read_ids(CLEAN)
    t1 = answers(1)
    wb_a = set(t1.index[t1["would_be"] == "A"]) & dev
    doc = {"keep_ids": str(CLEAN), "tier2_training_molecules": rates(2, dev), "tier1_dev_would_be_A": rates(1, wb_a), "git_commit": git_commit()}
    dump(doc, Path(a.out))
    for k in ("tier2_training_molecules", "tier1_dev_would_be_A"):
        d = doc[k]
        print(k, d["molecules"], "molecules;", {f: d[f]["answers"] for f in ("in_coconut", "in_taxonomy", "in_pubchemlite")}, "np", d["np_median"])


if __name__ == "__main__":
    main()
