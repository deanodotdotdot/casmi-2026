"""The cut over the formulas with a known structure against the plain top 20, molecule by molecule: the stage's recall
at cut 20 (recall_top20_t<tier>.csv: the first 20 formulas that have a known structure, every table scored in full on
those formulas) against its first run on the design measurement's shortlists (recall_plain_top20_t<tier>.csv: the
first 20 formulas, a large table's ranks rebuilt or estimated from a sample).

  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/cut_compare.py --tier 1

Reads the two per-molecule readings beside this script's folder and, for how each old shortlist was obtained, the
`method` column of build/isomers/shortlist_t<tier>.parquet (scored: read from scores of the whole table; exact: the
table scored in full by the measurement; estimated: ranks scaled from a uniform sample). It reads no answer: the
readings carry what it needs. Writes pipeline/results/formula_to_isomer/cut_compare_t<tier>.json: per set, the answers
each run found and both; every answer the old run found and the new one does not, with the old shortlist's method; the
answers gained; and, on the molecules whose old shortlist was read from unsampled scores (the measurement's own
comparison, design note "Count only formulas with a known structure toward the 20"), the answer's formula in the 20
and the candidates per molecule, old and new.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "pipeline" / "results" / "formula_to_isomer"
SHORTLISTS = ROOT / "build" / "isomers"


def compare(tier: int) -> dict:
    new = pd.read_csv(RESULTS / f"recall_top20_t{tier}.csv").set_index("molecule_id")
    old = pd.read_csv(RESULTS / f"recall_plain_top20_t{tier}.csv").set_index("molecule_id")
    method = pd.read_parquet(SHORTLISTS / f"shortlist_t{tier}.parquet", columns=["molecule_id", "method"]).drop_duplicates("molecule_id").set_index("molecule_id").method
    d = new[["set", "exact_mass", "status", "formula_in_top", "found", "n_candidates"]].join(
        old[["formula_in_top", "found", "n_candidates", "answer_formula_rank"]].add_suffix("_old"), how="left")
    if len(d) != len(new) or not set(old.index) <= set(new.index):
        raise RuntimeError("the old reading holds molecules the new one does not")
    d["in_old_run"] = d.index.isin(old.index)  # the old run read only the molecules whose answer's formula was enumerated
    for c in ("formula_in_top_old", "found_old"):
        d[c] = d[c].fillna(False).astype(bool)
    d["method"] = method.reindex(d.index).fillna("not in the old run")
    lost = d[d.found_old & ~d.found]
    sets = {"tier2_all": d} if tier == 2 else {s: d[d.set == s] for s in ("tier1_test_like", "tier1_gnps_in_a_database", "tier1_gnps_in_no_database")} | {"tier1_all": d}
    out = {"tier": tier, "new": f"recall_top20_t{tier}.csv", "old": f"recall_plain_top20_t{tier}.csv", "old_methods": method.value_counts().to_dict(),
           "sets": {}, "lost": [{"molecule_id": m, "set": r.set, "exact_mass": r.exact_mass, "old_rank": r.answer_formula_rank_old, "old_method": r.method,
                                 "new_status": r.status} for m, r in lost.iterrows()]}
    for name, g in sets.items():
        u = g[g.method == "scored"]  # the old shortlist read from unsampled scores
        out["sets"][name] = {
            "molecules": int(len(g)), "found_old": int(g.found_old.sum()), "found_new": int(g.found.sum()), "found_both": int((g.found & g.found_old).sum()),
            "lost": int((g.found_old & ~g.found).sum()), "gained": int((~g.found_old & g.found).sum()),
            "gained_by_old_method": g[~g.found_old & g.found].method.value_counts().to_dict(),
            "unsampled": {"molecules": int(len(u)),
                          "formula_in_20_old": round(float(u.formula_in_top_old.mean()), 4) if len(u) else None,
                          "formula_in_20_new": round(float(u.formula_in_top.mean()), 4) if len(u) else None,
                          "candidates_median_old": float(np.median(u.n_candidates_old)) if len(u) else None,
                          "candidates_median_new": float(np.median(u.n_candidates)) if len(u) else None}}
    (RESULTS / f"cut_compare_t{tier}.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    for name, s in out["sets"].items():
        u = s["unsampled"]
        print(f"tier {tier} {name:28s} {s['molecules']:5,}: found {s['found_old']:5,} -> {s['found_new']:5,} (lost {s['lost']}, gained {s['gained']}); "
              f"unsampled {u['molecules']:,}: formula in 20 {100 * u['formula_in_20_old']:.1f} -> {100 * u['formula_in_20_new']:.1f} %, "
              f"candidates median {u['candidates_median_old']:,.0f} -> {u['candidates_median_new']:,.0f}")
    print(f"tier {tier}: lost {len(out['lost'])}: {out['lost']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), required=True)
    compare(ap.parse_args().tier)


if __name__ == "__main__":
    main()
