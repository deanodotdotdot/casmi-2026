"""The acceptance reading of the isomer stage, the only code of the package that reads answers: per dev molecule, is
the answer's formula among the formulas the stage handed on, and is the answer among its candidates? A candidate is
the answer when its `key` equals the answer's `molecule_key` in build/benchmark/tier{1,2}_answers.parquet (that column
is the competition's identity key): exact equality, no aliases.

The denominator is every molecule of the set: a molecule the stage handed no formula for (its status in the stage's
molecules.parquet says why) is a miss. Tier 1 is read without its held-out slice
(legacy-pipeline/benchmark/frozen/final_slice_t1.txt): its rows are filtered out as the files are read, and a stage
output holding any of its molecules is refused. Sets: tier 1 test-like (slices np and tb); tier 1 GNPS uploads split
by the legacy benchmark's `would_be` label (build/merge/features_t1_AB.parquet: A or B, in a database once the
molecule's own library entry is set aside; 3, in no database); tier 1 all; tier 2 all. Every dev molecule is a library
molecule, so the list of known structures holds all of them, the "no database" ones only through the library that
measured them: their reach here is not what a molecule in no database would get.

  .venv/bin/python -I pipeline/formula_to_isomer/recall.py --tier 1 --stage build/formula_to_isomer/tier1/formula_to_isomer
        [--out pipeline/results/formula_to_isomer]

Writes <out>/recall_<cut>_t<tier>.csv (one row per molecule) and .json (by set: the answer's formula among the
formulas handed on, the answer among the candidates, the molecules where the first holds and the second does not, the
candidates per molecule, the stage's statuses; with the stage's record) and prints the summary. <cut> is the stage's:
`share` for the cut by share (the default), `top<N>` for the fixed cut of N formulas.

These are the legacy dev tiers. A change to the stage is tested on the evaluation datasets
(pipeline/results/evaluation/README.md; this stage's readings there: pipeline/results/formula_to_isomer/posterior_cut.md).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula.rules import pack_keys, parse_formula  # noqa: E402
from pipeline.formula_to_isomer import FINAL_SLICE, RESULTS  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402 (the legacy dev tiers: the shared inputs)
from pipeline.formula_to_isomer.stage import STATUSES  # noqa: E402

TEST_LIKE = ("np", "tb")


def held_out() -> list[str]:
    return sorted(set(FINAL_SLICE.read_text().split()))


def answers(tier: int) -> pd.DataFrame:
    """The tier's answers (molecule_id, molecule_key, molecular_formula, slice, exact_mass); tier 1 without the held-out
    slice, filtered as the file is read, and with its `would_be` label."""
    path = INPUTS / "benchmark" / f"tier{tier}_answers.parquet"
    cols = ["molecule_id", "molecule_key", "molecular_formula", "slice", "exact_mass"]
    if tier != 1:
        a = pq.read_table(path, columns=cols).to_pandas()
        a["would_be"] = None
        return a
    final = held_out()
    a = pq.read_table(path, columns=cols, filters=[("molecule_id", "not in", final)]).to_pandas()
    wb = pq.read_table(INPUTS / "merge" / "features_t1_AB.parquet", columns=["molecule_id", "would_be"],
                       filters=[("molecule_id", "in", sorted(a.molecule_id))]).to_pandas().drop_duplicates("molecule_id")
    if set(final) & (set(a.molecule_id) | set(wb.molecule_id)):
        raise RuntimeError("held-out molecules were read")
    return a.merge(wb, on="molecule_id", how="left")


def set_of(tier: int, slice_: str, would_be) -> str:
    if tier == 2:
        return "tier2"
    if slice_ in TEST_LIKE:
        return "tier1_test_like"
    return {"A": "tier1_gnps_in_a_database", "B": "tier1_gnps_in_a_database", "3": "tier1_gnps_in_no_database"}.get(would_be, "tier1_gnps_unlabelled")


def sets(tier: int, d: pd.DataFrame) -> dict:
    if tier == 2:
        return {"tier2_all": d}
    return {"tier1_test_like": d[d.set == "tier1_test_like"], "tier1_gnps_in_a_database": d[d.set == "tier1_gnps_in_a_database"],
            "tier1_gnps_in_no_database": d[d.set == "tier1_gnps_in_no_database"], "tier1_all": d}


def read(tier: int, stage, out=RESULTS, log=print) -> dict:
    t0 = time.time()
    stage, out = Path(stage), Path(out)
    record = json.loads((stage / "record.json").read_text())
    top = int(record["config"]["top"])
    rule = record["config"].get("rule", "top")  # a record written before stage version 3 has the fixed cut
    cut = "share" if rule == "share" else f"top{top}"
    mols = pq.read_table(stage / "molecules.parquet").to_pandas().set_index("molecule_id")
    if tier == 1 and set(held_out()) & set(mols.index):
        raise RuntimeError(f"the stage output holds held-out molecules; run the chain without them (--exclude {FINAL_SLICE})")
    a = answers(tier)
    missing = sorted(set(a.molecule_id) - set(mols.index))
    if missing:
        raise RuntimeError(f"{len(missing)} molecules of tier {tier} are not in the stage's output (e.g. {missing[:3]}); run the chain on the whole tier")
    cand = pq.read_table(stage / "candidates.parquet", columns=["molecule_id", "formula_key", "formula_rank", "key"])
    cand = cand.set_column(cand.schema.get_field_index("key"), "key", cand.column("key").cast(pa.string()))
    taken = cand.select(["molecule_id", "formula_key", "formula_rank"]).group_by(["molecule_id", "formula_key", "formula_rank"]).aggregate([]).to_pandas()
    taken_rank = {(m, int(k)): int(r) for m, k, r in zip(taken.molecule_id, taken.formula_key, taken.formula_rank)}
    ans = pa.table({"molecule_id": pa.array(a.molecule_id, pa.string()), "key": pa.array(a.molecule_key, pa.string())})
    hits = cand.join(ans, keys=["molecule_id", "key"], join_type="inner").to_pandas()
    hits = hits.sort_values(["molecule_id", "formula_rank", "formula_key"], kind="stable")
    first = hits.drop_duplicates("molecule_id").set_index("molecule_id")
    n_hits = hits.groupby("molecule_id").size()
    rows = []
    for r in a.itertuples(index=False):
        c = parse_formula(r.molecular_formula)
        akey = int(pack_keys(c)[0]) if c is not None else None
        rank = taken_rank.get((r.molecule_id, akey)) if akey is not None else None
        m = mols.loc[r.molecule_id]
        found = r.molecule_id in first.index
        rows.append({"molecule_id": r.molecule_id, "set": set_of(tier, r.slice, r.would_be), "slice": r.slice, "would_be": r.would_be,
                     "exact_mass": r.exact_mass, "status": m.status, "n_formulas": int(m.n_formulas), "n_scored": int(m.n_scored),
                     "n_taken": int(m.n_taken), "n_candidates": int(m.n_candidates),
                     "formula_in_top": rank is not None, "answer_formula_rank": rank if rank is not None else np.nan,
                     "found": found, "found_formula_rank": float(first.formula_rank[r.molecule_id]) if found else np.nan,
                     "found_under_answer_formula": bool(found and int(first.formula_key[r.molecule_id]) == akey),
                     "answer_rows": int(n_hits.get(r.molecule_id, 0))})
    d = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    name = f"recall_{cut}_t{tier}"
    d.to_csv(out / f"{name}.csv", index=False)

    def q(x, p):
        return float(np.quantile(x, p)) if len(x) else None

    def group(g: pd.DataFrame) -> dict:
        broken = g[g.formula_in_top & ~g.found]
        return {"molecules": int(len(g)), "by_status": {s: int((g.status == s).sum()) for s in STATUSES},
                "formula_in_top": int(g.formula_in_top.sum()), "formula_in_top_share": round(float(g.formula_in_top.mean()), 4) if len(g) else None,
                "answer_among_candidates": int(g.found.sum()), "answer_among_candidates_share": round(float(g.found.mean()), 4) if len(g) else None,
                "formula_in_top_answer_not_found": broken.molecule_id.tolist(),
                "answer_found_under_another_formula": g[g.found & ~g.found_under_answer_formula].molecule_id.tolist(),
                "candidates_per_molecule": {"median": q(g.n_candidates, .5), "p90": q(g.n_candidates, .9), "max": int(g.n_candidates.max()) if len(g) else None},
                "formulas_taken_median": q(g.n_taken, .5)}

    summary = {"tier": tier, "cut": cut, "rule": rule, "top": top, "min_share": record["config"].get("min_share"), "stage": str(stage), "stage_record": record, "held_out_excluded": tier == 1,
               "match": "candidate key == answers.molecule_key, exact", "sets": {k: group(g) for k, g in sets(tier, d).items()},
               "seconds_reading": round(time.time() - t0, 1)}
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    log(f"tier {tier}, cut {cut}: the answer among the candidates / its formula among the formulas handed on; candidates per molecule (median, p90)")
    for k, g in summary["sets"].items():
        log(f"  {k:28s} {g['molecules']:5,} molecules: found {g['answer_among_candidates']:5,}, formula in top {g['formula_in_top']:5,}; "
            f"candidates {g['candidates_per_molecule']['median']:g} / {g['candidates_per_molecule']['p90']:g}; "
            f"formula in top but answer not found: {len(g['formula_in_top_answer_not_found'])}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), required=True)
    ap.add_argument("--stage", required=True, help="the stage's output directory (pipeline/formula_to_isomer/stage.py --out)")
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args()
    read(a.tier, a.stage, a.out)


if __name__ == "__main__":
    main()
