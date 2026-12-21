"""Two scoring runs of one tier side by side: are the scores the same, and what did each cost?
(pipeline/results/formula_rank/scorer_rank.md, "The compiled pass").

  .venv/bin/python -I pipeline/results/formula_rank/scripts/scorer_speed.py --tier 1 --old DIR --new DIR [--results DIR]

Each DIR is a `scorer_rank.py score` output (scores.parquet, molecules.parquet, record.json). Compares every score of
every formula the two runs share, exactly (NaN equal to NaN), and reads the cost from the records: wall seconds, the
workers' seconds (each task's own clock, so they include waiting when the cores are oversubscribed), and per mass band
the workers' seconds and the milliseconds per formula scored. A run scores at most its cap of formulas per molecule, so
the record also projects each run to whole tables (a molecule's seconds per scored formula times its table's size):
per band, and the costliest molecules. And it counts the formulas whose rank within their molecule differs between the
runs under each score. Writes <results>/scorer_speed_t<tier>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
BANDS = [157, 300, 500, 700, 900, 1200]
LABELS = [f"{a}-{b}" for a, b in zip(BANDS[:-1], BANDS[1:])]
COLUMNS = ("explained", "llr_hits", "llr", "deviation", "log_ions", "log_pairs")


def cost(d: Path, tier: int) -> dict:
    record = json.loads((d / "record.json").read_text())
    mols = pd.read_parquet(d / "molecules.parquet")
    a = pq.read_table(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet", columns=["molecule_id", "exact_mass"]).to_pandas()
    mols = mols.merge(a, on="molecule_id")
    mols["band"] = pd.cut(mols.exact_mass, BANDS, right=False, labels=LABELS).astype(str)
    by_band = {}
    for b in LABELS:
        g = mols[mols.band == b]
        if len(g):
            full = g.seconds / g.n_scored * g.n_formulas
            by_band[b] = {"molecules": int(len(g)), "formulas_scored": int(g.n_scored.sum()), "worker_seconds": float(g.seconds.sum()),
                          "ms_per_formula": float(1e3 * g.seconds.sum() / g.n_scored.sum()),
                          "whole_tables": {"formulas": int(g.n_formulas.sum()), "formulas_per_molecule_median": float(g.n_formulas.median()),
                                           "worker_seconds": float(full.sum()), "worker_seconds_per_molecule_median": float(full.median()),
                                           "worker_seconds_per_molecule_max": float(full.max())}}
    mols["whole_table_seconds"] = mols.seconds / mols.n_scored * mols.n_formulas
    top = mols.sort_values("whole_table_seconds", ascending=False).head(5)
    return {"directory": str(d), "git_commit": record.get("git_commit"), "scorer_parameters": record.get("scorer_parameters"),
            "processes": record.get("processes"), "seconds_wall": record.get("seconds_wall"), "worker_seconds": record.get("seconds_cpu"),
            "formulas_scored": record.get("formulas_scored"), "by_band": by_band,
            "whole_tables": {"formulas": int(mols.n_formulas.sum()), "worker_seconds": float(mols.whole_table_seconds.sum()),
                             "costliest_molecules": [{"molecule_id": r.molecule_id, "exact_mass": float(r.exact_mass), "formulas": int(r.n_formulas),
                                                      "usable_spectra": int(r.n_spectra_usable), "worker_seconds": float(r.whole_table_seconds)} for r in top.itertuples()]}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--results", default=str(ROOT / "pipeline" / "results" / "formula_rank"))
    a = ap.parse_args()
    old, new = Path(a.old), Path(a.new)
    so = pq.read_table(old / "scores.parquet").to_pandas()
    sn = pq.read_table(new / "scores.parquet").to_pandas()
    columns = [c for c in COLUMNS if c in so.columns and c in sn.columns]
    m = sn.merge(so, on=["molecule_id", "formula_key"], suffixes=("_new", "_old"), how="outer", indicator=True)
    both = m[m._merge == "both"]
    same = {c: bool(np.array_equal(both[f"{c}_new"].to_numpy(), both[f"{c}_old"].to_numpy(), equal_nan=True)) for c in columns}
    differing = {c: int((~((both[f"{c}_new"] == both[f"{c}_old"]) | (both[f"{c}_new"].isna() & both[f"{c}_old"].isna()))).sum()) for c in columns}
    ranks = {}
    for c in ("llr", "llr_hits", "explained"):
        if c in columns:
            ro = both.groupby("molecule_id")[f"{c}_old"].rank(method="min", ascending=False)
            rn = both.groupby("molecule_id")[f"{c}_new"].rank(method="min", ascending=False)
            moved = (ro != rn) & ~(ro.isna() & rn.isna())
            ranks[c] = {"formulas_whose_rank_differs": int(moved.sum()), "answers_whose_rank_differs": int((moved & both.is_answer_new).sum())}
    largest = {c: float(np.nanmax(np.abs(both[f"{c}_new"].to_numpy(np.float64) - both[f"{c}_old"].to_numpy(np.float64)))) for c in columns}
    out = {"tier": a.tier, "scores": {"rows_old": int(len(so)), "rows_new": int(len(sn)), "rows_in_both": int(len(both)),
                                      "rows_in_one_only": int((m._merge != "both").sum()), "columns_identical": same, "rows_differing": differing,
                                      "largest_absolute_difference": largest, "ranks_within_molecule": ranks,
                                      "stored_as": str(sn[columns[0]].dtype)},
           "old": cost(old, a.tier), "new": cost(new, a.tier)}
    out["speedup"] = {"wall": out["old"]["seconds_wall"] / out["new"]["seconds_wall"], "worker_seconds": out["old"]["worker_seconds"] / out["new"]["worker_seconds"],
                      "by_band": {b: out["old"]["by_band"][b]["worker_seconds"] / out["new"]["by_band"][b]["worker_seconds"] for b in out["new"]["by_band"] if b in out["old"]["by_band"]}}
    path = Path(a.results) / f"scorer_speed_t{a.tier}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    s = out["scores"]
    print(f"tier {a.tier}: {s['rows_in_both']:,} formulas in both runs ({s['rows_in_one_only']} in one only); identical: "
          + ", ".join(f"{c} {'yes' if v else 'NO (' + str(differing[c]) + ' rows)'}" for c, v in same.items()))
    print(f"  wall {out['old']['seconds_wall']:,.0f} -> {out['new']['seconds_wall']:,.0f} s (x{out['speedup']['wall']:.1f}) on {out['new']['processes']} processes; "
          f"workers {out['old']['worker_seconds']:,.0f} -> {out['new']['worker_seconds']:,.0f} s (x{out['speedup']['worker_seconds']:.1f})")
    print("  largest differences: " + ", ".join(f"{c} {v:.2g}" for c, v in largest.items() if v > 0) + "; ranks that differ: "
          + ", ".join(f"{c} {v['formulas_whose_rank_differs']}" for c, v in ranks.items()))
    for k in ("old", "new"):
        w = out[k]["whole_tables"]
        print(f"  whole tables, {k}: {w['formulas']:,} formulas, {w['worker_seconds'] / 3600:,.1f} worker-hours; costliest "
              + "; ".join(f"{m['exact_mass']:.0f} Da {m['formulas']:,} formulas {m['worker_seconds'] / 3600:.1f} h" for m in w["costliest_molecules"][:3]))
    for b, v in out["new"]["by_band"].items():
        o = out["old"]["by_band"][b]
        print(f"  {b:>9}: {v['formulas_scored']:>9,} formulas  {o['ms_per_formula']:8.3f} -> {v['ms_per_formula']:8.3f} ms per formula  workers {o['worker_seconds']:>9,.0f} -> {v['worker_seconds']:>8,.0f} s  x{out['speedup']['by_band'][b]:.1f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
