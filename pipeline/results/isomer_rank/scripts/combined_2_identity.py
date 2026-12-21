"""The identity checks of branch exp-combined-2 (combined_2.md): a set run through the ranking stage on this branch
gives the same ranked output, row for row, as a recorded run of the same set made on another branch.

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined_2_identity.py [--post-merge]

Each check compares two `ranked.parquet` files (the stage's output, library off): the same rows in the same order
(molecule, rank, key, SMILES, formula), and every score column equal, exactly or within 1e-9. It writes
`combined_2_identity.json` beside this script's page. Every path it reads is read only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
VIEW = "up_to_3_spectra"
HERE = ROOT / "build" / "evaluation_runs" / "branches" / "exp-combined-2"
MAIN = Path("/home/dean/mass-spec/build/evaluation_runs")  # main's runs (commit e333b885: main's code; f0cdf2de changed documents only)
COMBINED = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined")
PUBCHEM_ONLY_SHARE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
REFIT = Path("/home/dean/mass-spec-exp-annotated-refit/build/evaluation_runs/branches/exp-annotated-refit")
DEFAULT = "ranker-glacier-fragments-analogues"
VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
STEP_C = VENDOR + "-refit-c"
KEYS = ("molecule_id", "rank", "key", "smiles", "formula_key", "formula_rank", "promoted", "source")
SCORES = ("score", "prior", "formula", "spectral", "fragment", "analogue", "simulated", "library_cosine")


def run_dir(tree: Path, ds: str, name: str, treated: bool) -> Path:
    return tree / ds / VIEW / f"isomer_rank_{name.replace('-', '_')}{'__set' if treated else ''}_nolib"


def compare(a: Path, b: Path) -> dict:
    ta, tb = pq.read_table(a / "ranked.parquet").to_pandas(), pq.read_table(b / "ranked.parquet").to_pandas()
    ra, rb = json.loads((a / "record.json").read_text()), json.loads((b / "record.json").read_text())
    out = {"this_branch": str(a), "recorded": str(b), "commit_here": ra.get("git_commit"), "commit_recorded": rb.get("git_commit"),
           "rows_here": len(ta), "rows_recorded": len(tb), "molecules": int(ta.molecule_id.nunique())}
    if len(ta) != len(tb) or list(ta.columns) != list(tb.columns):
        out["identical"] = False
        out["why"] = "different row counts or columns"
        return out
    same_keys = {c: bool((ta[c].fillna(-1).to_numpy() == tb[c].fillna(-1).to_numpy()).all()) for c in KEYS if c in ta.columns}
    diffs = {}
    for c in SCORES:
        if c in ta.columns:
            x, y = ta[c].to_numpy(float), tb[c].to_numpy(float)
            both_nan = np.isnan(x) & np.isnan(y)
            d = np.where(both_nan, 0.0, np.abs(x - y))
            diffs[c] = float(np.nanmax(d)) if len(d) else 0.0
    out["same_rows_in_order"] = same_keys
    out["max_abs_score_difference"] = diffs
    out["identical"] = all(same_keys.values()) and all(v <= 1e-9 for v in diffs.values())
    return out


POST = ROOT / "build" / "combined_2" / "post_merge_runs"  # the runs made after merging exp-class-weights (--post-merge)


def post_merge() -> None:
    """After the merge of exp-class-weights (its option touches the stage and the combiner): the default, the reading's
    other library-off sets, the vendor set and step C, run again on TIMS Bench plant standards into POST, against this
    branch's runs of them made before that merge."""
    ds = "timsbench_plant_standards"
    res = []
    for name, treated in ((DEFAULT, False), ("ranker-glacier", False), ("ranker-fragments-analogues", False), ("formula-only", False),
                          (VENDOR, True), (STEP_C, True)):
        r = {"what": "after the merge of exp-class-weights, against this branch's run before it", "set": name, "dataset": ds,
             **compare(run_dir(POST, ds, name, treated), run_dir(HERE, ds, name, treated))}
        res.append(r)
        print(f"{name:75s} {ds} rows {r['rows_here']:6d} / {r['rows_recorded']:6d} identical {r['identical']}")
    out = ROOT / "pipeline" / "results" / "isomer_rank" / "combined_2_identity_post_merge.json"
    out.write_text(json.dumps({"what": "identity checks after the merge of exp-class-weights (combined_2.md)", "checks": res}, indent=1) + "\n")
    print(f"wrote {out}")
    sys.exit(0 if all(r["identical"] for r in res) else 1)


def main() -> None:
    if sys.argv[1:] == ["--post-merge"]:
        return post_merge()
    checks = [("the default set, as on main", DEFAULT, "timsbench_plant_standards", run_dir(HERE, "timsbench_plant_standards", DEFAULT, False),
               run_dir(MAIN, "timsbench_plant_standards", DEFAULT, False))]
    for other in ("ranker-glacier", "ranker-fragments-analogues", "formula-only"):  # the reading's other library-off runs
        checks.append((f"{other}, as on main", other, "timsbench_plant_standards", run_dir(HERE, "timsbench_plant_standards", other, False),
                       run_dir(MAIN, "timsbench_plant_standards", other, False)))
    for ds in ("casmi2017", "casmi2022_transfer"):  # the default's runs of the pubchem-only-share reading (merged into main)
        checks.append(("the default set, as on pubchem-only-share", DEFAULT, ds, run_dir(HERE, ds, DEFAULT, False), run_dir(PUBCHEM_ONLY_SHARE, ds, DEFAULT, False)))
    for ds in ("casmi2017", "casmi2022_transfer"):
        checks.append(("the vendor set, as on exp-combined", VENDOR, ds, run_dir(HERE, ds, VENDOR, True), run_dir(COMBINED, ds, VENDOR, True)))
        checks.append(("the step-C set, as on exp-annotated-refit", STEP_C, ds, run_dir(HERE, ds, STEP_C, True), run_dir(REFIT, ds, STEP_C, True)))
    res = []
    for what, name, ds, a, b in checks:
        if not (a / "ranked.parquet").exists():
            print(f"{what} on {ds}: not run here ({a})")
            continue
        r = {"what": what, "set": name, "dataset": ds, **compare(a, b)}
        res.append(r)
        print(f"{what:45s} {ds:26s} rows {r['rows_here']:7d} / {r['rows_recorded']:7d} identical {r['identical']} "
              f"max score diff {max(r.get('max_abs_score_difference', {'-': float('nan')}).values()):.3g}")
    out = ROOT / "pipeline" / "results" / "isomer_rank" / "combined_2_identity.json"
    out.write_text(json.dumps({"what": "identity checks of branch exp-combined-2 (combined_2.md)", "checks": res}, indent=1) + "\n")
    print(f"wrote {out}")
    sys.exit(0 if all(r["identical"] for r in res) else 1)


if __name__ == "__main__":
    main()
