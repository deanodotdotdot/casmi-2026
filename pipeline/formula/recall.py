"""The acceptance reading of the formula stage (pipeline/docs/per-query-formula-enumeration.md, implementation
step 3): for every dev molecule with a known answer, is the answer's formula among the stage's rows for that molecule?
Tier 1 without the final slice (legacy-pipeline/benchmark/frozen/final_slice_t1.txt, whose answers are never read: the reading refuses a
stage output that holds any of them), by slice; tier 2 whole. A miss is attributed to its cause: the answer's formula
is outside the element set or charged, or fails a physical rule (pipeline/formula/rules.py), or its mass lies outside every
window the stage drew (how far from the consensus mass, in ppm), or none of these, which would be a bug in the
enumerator. The element set is the run's own (its record's limits: a run with --elements CHNOPS misses a halogenated
answer by the element set, not by a bug). The table's size is read too: formulas per molecule by mass band, and the
run's seconds.

  .venv/bin/python -I pipeline/formula/recall.py --tier 1 --stage build/formula/tier1 [--out pipeline/results/formula]

Writes <out>/recall_t<tier>.json (the summary) and <out>/recall_t<tier>.csv (one row per molecule: slice, exact mass,
spectra, formulas, found, cause, ppm of the answer against the consensus mass) and prints the README's table.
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
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula import FINAL_SLICE, RESULTS  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402 (the legacy dev tiers: the shared inputs)
from pipeline.formula.rules import ELEMENTS, MASSES, failing_rule, pack_keys, parse_formula  # noqa: E402
from pipeline.formula.stage import part_files  # noqa: E402

BANDS = [157, 300, 500, 700, 900, 1160]


def answers(tier: int) -> pd.DataFrame:
    a = pq.read_table(INPUTS / "benchmark" / f"tier{tier}_answers.parquet",
                      columns=["molecule_id", "molecular_formula", "exact_mass", "slice", "n_query_spectra"]).to_pandas()
    if tier == 1:
        final = set(FINAL_SLICE.read_text().split())
        a = a[~a.molecule_id.isin(final)]
    return a.reset_index(drop=True)


def membership(stage_dir, wanted: dict) -> dict:
    """{molecule_id: whether its answer's formula key (wanted[molecule_id], a uint64) occurs among its rows}, read part
    by part (each molecule's rows are contiguous within a part) on the molecule_id and formula_key columns alone."""
    found = {mid: False for mid in wanted}
    for path in part_files(stage_dir):
        t = pq.read_table(path, columns=["molecule_id", "formula_key"])
        ids = np.asarray(t.column("molecule_id").to_pylist(), dtype=object)
        if len(ids) == 0:
            continue
        keys = t.column("formula_key").to_numpy().astype(np.uint64)
        cuts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
        for s, e in zip(cuts[:-1], cuts[1:]):
            mid = ids[s]
            w = wanted.get(mid)
            if w is None or found.get(mid):
                continue
            found[mid] = bool((keys[s:e] == w).any())
    return found


def cause_of(formula: str, counts, mass: float, lo: list, hi: list, consensus: float, limits: dict | None = None) -> str:
    """Why an answer's formula is absent. `limits` the run's per-element maxima (its record's config.limits: None is
    unbounded, 0 an element left out of the set); an answer over a limit is missed by the element set (or by a cap)."""
    if counts is None:
        if formula.endswith(("+", "-")):
            return "charged"
        return "element set"
    over = [e for e, n in zip(ELEMENTS, np.asarray(counts).tolist()) if limits and limits.get(e) is not None and n > limits[e]]
    if over:
        return "element set" if all(limits[e] == 0 for e in over) else "limits"
    rule = failing_rule(counts)[0]
    if rule is not None:
        return f"rule: {rule}"
    fm = float(np.asarray(counts, np.float64) @ MASSES)
    if not any(a <= fm < b for a, b in zip(lo, hi)):
        return "window"
    return "bug"


def read(tier: int, stage: Path, out: Path, log=print) -> dict:
    t0 = time.time()
    stage, out = Path(stage), Path(out)
    record = json.loads((stage / "record.json").read_text())
    mols = pq.read_table(stage / "molecules.parquet").to_pandas().set_index("molecule_id")
    a = answers(tier)
    if tier == 1:
        final = set(FINAL_SLICE.read_text().split())
        inside = final & set(mols.index)
        if inside:
            raise RuntimeError(f"the stage output holds {len(inside)} final-slice molecules; rerun it with --exclude {FINAL_SLICE}")
    a = a[a.molecule_id.isin(mols.index)].reset_index(drop=True)
    wanted = {mid: parse_formula(f) for mid, f in zip(a.molecule_id, a.molecular_formula)}
    found = membership(stage, {k: pack_keys(v)[0] for k, v in wanted.items() if v is not None})
    rows = []
    for r in a.itertuples(index=False):
        m = mols.loc[r.molecule_id]
        c = wanted[r.molecule_id]
        ok = bool(found.get(r.molecule_id, False))
        fm = float(np.asarray(c, np.float64) @ MASSES) if c is not None else float("nan")
        rows.append({"molecule_id": r.molecule_id, "slice": r.slice, "exact_mass": r.exact_mass, "n_spectra": int(m.n_spectra), "n_formulas": int(m.n_formulas),
                     "found": ok, "cause": None if ok else cause_of(r.molecular_formula, c, fm, list(m.window_lo), list(m.window_hi), m.consensus_mass,
                                                                     record["config"].get("limits")),
                     "ppm_consensus": (fm - m.consensus_mass) / m.consensus_mass * 1e6 if np.isfinite(fm) and m.n_spectra else float("nan")})
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"recall_t{tier}.csv", index=False)

    def group(g: pd.DataFrame) -> dict:
        miss = g[~g.found]
        return {"molecules": int(len(g)), "found": int(g.found.sum()), "recall": round(float(g.found.mean()), 4) if len(g) else None,
                "misses": int(len(miss)), "by_cause": {k: int(v) for k, v in miss.cause.value_counts().items()}}

    summary = {"tier": tier, "stage": str(stage), "stage_record": record, "final_slice_excluded": tier == 1, "all": group(df),
               "by_slice": {s: group(g) for s, g in df.groupby("slice")} if tier == 1 else None}
    band = pd.cut(mols.index.map(lambda m: a.set_index("molecule_id").exact_mass.get(m, np.nan)) if False else df.exact_mass, BANDS, right=False)
    size = df.groupby(band, observed=True).n_formulas.agg(["size", "median", "max", "sum"])
    summary["formulas_per_molecule_by_band"] = {str(k): {"molecules": int(v["size"]), "median": float(v["median"]), "max": int(v["max"]), "total": int(v["sum"])}
                                                for k, v in size.iterrows()}
    summary["formulas_total"] = int(df.n_formulas.sum())
    summary["seconds_reading"] = round(time.time() - t0, 1)
    (out / f"recall_t{tier}.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    log(f"\ntier {tier}: {summary['all']['found']:,} of {summary['all']['molecules']:,} answers' formulas in the table "
        f"({summary['all']['recall'] * 100:.2f} %); misses {summary['all']['by_cause']}")
    if tier == 1:
        for s, g in summary["by_slice"].items():
            log(f"  slice {s:5s}: {g['found']:,} of {g['molecules']:,} ({g['recall'] * 100:.2f} %), misses {g['by_cause']}")
    log("  formulas per molecule by band: " + "; ".join(f"{k}: n={v['molecules']} median {v['median']:g} max {v['max']:,}" for k, v in summary["formulas_per_molecule_by_band"].items()))
    log(f"  table {summary['formulas_total']:,} rows in {record['counts'].get('parts', '?')} parts; stage {record['timing_s']['total']} s on "
        f"{record['timing_s']['processes']} processes; reading {summary['seconds_reading']} s")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), required=True)
    ap.add_argument("--stage", required=True, help="the stage's output directory (pipeline/formula/stage.py --out)")
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args()
    read(a.tier, a.stage, a.out)


if __name__ == "__main__":
    main()
