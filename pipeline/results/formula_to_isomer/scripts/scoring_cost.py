"""What the scoring stage costs when it scores only the formulas with a known structure, against scoring every
enumerated formula, per mass band on a dev tier; and the check that a restricted score is the full score, bit for bit.

  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/scoring_cost.py --tier 1 [--processes 28]

Reads the pipeline's outputs for the tier (build/formula_to_isomer/tier<N>/formula and formula_rank, written by
pipeline/run.py) and the tier's spectra (build/benchmark/tier<N>_queries.parquet); no answer. Per molecule:

  restricted  the stage's own CPU seconds for the formulas it scored (formula_rank/molecules.parquet: seconds, n_scored)
  full        every formula of the enumerator's table scored here, one at a time and timed (score.Scan.scores, the call
              score.formula_scores makes per formula), when the table holds at most FULL_MAX formulas. Above, a uniform
              sample of SAMPLE formulas (seeded by the molecule's position) is scored and timed, and the table's cost is
              estimated as its size times the sample's mean seconds per formula (`full_measured` false)
  equal       every restricted row's six scores against the same formula's scores here, bit for bit. On a sampled
              molecule the restricted formulas are scored here too, mixed into the sample's chunks

Mass bands are by the molecule's consensus mass (formula/molecules.parquet): what a notebook sees, not the answer's.
Writes pipeline/results/formula_to_isomer/scoring_cost_t<tier>.json and prints the table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula.rules import ELEMENTS  # noqa: E402
from pipeline.formula_rank import stage as FR  # noqa: E402

FULL_MAX = 20_000
SAMPLE = 1_000
CHUNK = 500
BANDS = [0, 300, 500, 700, 900, 10_000]
BAND_LABELS = ["<300", "300-500", "500-700", "700-900", ">=900"]
RESULTS = ROOT / "pipeline" / "results" / "formula_to_isomer"


def rows_to_score(parts: list, plan: dict, restricted: dict) -> dict:
    """{molecule_id: (keys, counts, in_sample)} from the enumerator's parts: every row of a molecule whose plan is
    None, else the rows at the plan's positions (the uniform sample) and the rows whose key the stage scored."""
    acc, offset = {m: [] for m in plan}, {m: 0 for m in plan}
    for p in parts:
        t = pq.read_table(p, columns=["molecule_id", "formula_key", *ELEMENTS])
        d = t.column("molecule_id").combine_chunks().dictionary_encode()
        idx, names = d.indices.to_numpy(), d.dictionary.to_pylist()
        keys = t.column("formula_key").to_numpy()
        counts = np.stack([t.column(e).to_numpy() for e in ELEMENTS], axis=1).astype(np.int16)
        cuts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1], True])
        for a, b in zip(cuts[:-1], cuts[1:]):
            m = names[idx[a]]
            want = plan[m]
            if want is None:
                sel, sample = np.arange(a, b), np.ones(b - a, bool)
            else:
                lo = offset[m]
                pos = want[(want >= lo) & (want < lo + b - a)] - lo
                sample = np.zeros(b - a, bool)
                sample[pos] = True
                keep = sample | np.isin(keys[a:b], restricted[m])
                sel, sample = a + np.flatnonzero(keep), sample[keep]
            acc[m].append((keys[sel], counts[sel], sample))
            offset[m] += b - a
    return {m: tuple(np.concatenate([x[i] for x in v]) for i in range(3)) for m, v in acc.items() if v}


def time_task(task):
    """One chunk of a molecule's formulas, each scored and timed alone: (molecule_id, start, scores (n, 6), seconds (n,))."""
    mid, start, specs, counts = task
    from pipeline.formula_rank import score, spectra
    tg = spectra.Targets(spectra.spectra_of_specs(specs))
    out, sec = np.full((len(counts), len(score.SCORES)), np.nan), np.zeros(len(counts))
    if tg.n_spectra:
        scan = score.Scan(tg, score.CHANCE_WINDOW)
        for i, c in enumerate(counts.astype(np.int64)):
            t0 = time.perf_counter()
            out[i] = scan.scores(c, score.PI, score.PRIOR)
            sec[i] = time.perf_counter() - t0
    return mid, start, out, sec


def q(x, p):
    x = np.asarray(x, np.float64)
    return float(np.quantile(x, p)) if len(x) else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), required=True)
    ap.add_argument("--processes", type=int, default=min(28, len(os.sched_getaffinity(0))))
    a = ap.parse_args()
    from pipeline.formula.stage import git_commit, part_files  # here: the workers import this script, and that module builds a mass table at import
    t0 = time.time()
    base = ROOT / "build" / "formula_to_isomer" / f"tier{a.tier}"
    fm = pd.read_parquet(base / "formula" / "molecules.parquet", columns=["molecule_id", "consensus_mass", "n_formulas"]).set_index("molecule_id")
    rm = pd.read_parquet(base / "formula_rank" / "molecules.parquet").set_index("molecule_id")
    rs = FR.read_scores(base / "formula_rank").to_pandas()
    restricted = {m: g.formula_key.to_numpy() for m, g in rs.groupby("molecule_id")}
    restricted.update({m: np.zeros(0, np.uint64) for m in fm.index if m not in restricted})
    plan = {m: None if int(n) <= FULL_MAX else np.sort(np.random.default_rng(i).choice(int(n), SAMPLE, replace=False))
            for i, (m, n) in enumerate(fm.n_formulas.items()) if n > 0}
    rows = rows_to_score(part_files(base / "formula"), plan, restricted)
    specs = FR.read_spectra(ROOT / "build" / "benchmark" / f"tier{a.tier}_queries.parquet", list(fm.index))
    tasks = [(m, s, specs[m], rows[m][1][s:s + CHUNK]) for m in sorted(rows, key=lambda m: -len(rows[m][0])) for s in range(0, len(rows[m][0]), CHUNK)]
    print(f"tier {a.tier}: {sum(len(r[0]) for r in rows.values()):,} formulas of {len(rows):,} molecules as {len(tasks):,} tasks "
          f"({sum(p is not None for p in plan.values())} molecules sampled) [{time.time() - t0:.0f} s]", flush=True)
    scores = {m: np.full((len(rows[m][0]), 6), np.nan) for m in rows}
    sec = {m: np.zeros(len(rows[m][0])) for m in rows}
    from multiprocessing import get_context
    with get_context("spawn").Pool(a.processes) as pool:
        for i, (m, s, sc, dt) in enumerate(pool.imap_unordered(time_task, tasks, chunksize=1), 1):
            scores[m][s:s + len(sc)], sec[m][s:s + len(dt)] = sc, dt
            if i % 500 == 0 or i == len(tasks):
                print(f"  {i:,} / {len(tasks):,} tasks [{time.time() - t0:.0f} s]", flush=True)

    per, compared, differing = [], 0, 0
    names = list(FR.SCHEMA.names[2:])
    by_molecule = {m: g.set_index("formula_key") for m, g in rs.groupby("molecule_id")}
    for m in fm.index:
        n = int(fm.n_formulas[m])
        r = {"molecule_id": m, "consensus_mass": float(fm.consensus_mass[m]), "n_formulas": n, "n_restricted": int(rm.n_scored[m]),
             "restricted_s": float(rm.seconds[m]), "full_measured": plan.get(m) is None, "full_s": 0.0}
        if m in rows:
            k, _, sample = rows[m]
            r["full_s"] = float(sec[m].sum()) if plan[m] is None else float(n * sec[m][sample].mean())
            g = by_molecule.get(m, rs.iloc[:0].set_index("formula_key"))
            pos = pd.Series(np.arange(len(k)), index=k).loc[g.index.to_numpy()].to_numpy()
            mine, theirs = scores[m][pos], g[names].to_numpy()
            same = np.all((mine == theirs) | (np.isnan(mine) & np.isnan(theirs)), axis=1)
            compared += len(same)
            differing += int((~same).sum())
        per.append(r)
    d = pd.DataFrame(per)
    d["band"] = pd.cut(d.consensus_mass, BANDS, right=False, labels=BAND_LABELS).astype(str)

    def block(g: pd.DataFrame) -> dict:
        return {"molecules": int(len(g)), "full_measured": int(g.full_measured.sum()), "full_estimated": int((~g.full_measured).sum()),
                "formulas_median": q(g.n_formulas, .5), "formulas_max": int(g.n_formulas.max()),
                "restricted_formulas_median": q(g.n_restricted, .5), "restricted_formulas_max": int(g.n_restricted.max()),
                "full_s_median": q(g.full_s, .5), "full_s_max": float(g.full_s.max()), "full_s_total": float(g.full_s.sum()),
                "restricted_s_median": q(g.restricted_s, .5), "restricted_s_max": float(g.restricted_s.max()), "restricted_s_total": float(g.restricted_s.sum())}

    record = {"tier": a.tier, "full_max": FULL_MAX, "sample": SAMPLE, "processes": a.processes, "seconds": "CPU seconds of scoring, per molecule",
              "bands": "consensus mass (Da)", "all": block(d), "by_band": {b: block(g) for b, g in d.groupby("band", sort=False)},
              "equal": {"restricted_rows_compared": compared, "rows_differing": differing, "comparison": "the six scores, float64, bit for bit (NaN equal to NaN)"},
              "restricted_stage_record": json.loads((base / "formula_rank" / "record.json").read_text())["timing_s"],
              "seconds_wall": round(time.time() - t0, 1), "git_commit": git_commit(ROOT)}
    record["by_band"] = {b: record["by_band"][b] for b in BAND_LABELS if b in record["by_band"]}
    (RESULTS / f"scoring_cost_t{a.tier}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"tier {a.tier}: CPU seconds per molecule, full (median / max; molecules measured + estimated) against restricted (median / max)")
    for b, x in list(record["by_band"].items()) + [("all", record["all"])]:
        print(f"  {b:>8} {x['molecules']:5,} molecules, {x['formulas_median']:>9,.0f} formulas (median), {x['restricted_formulas_median']:>4,.0f} restricted: "
              f"full {x['full_s_median']:9.2f} / {x['full_s_max']:11.1f} s ({x['full_measured']} + {x['full_estimated']}), total {x['full_s_total'] / 3600:8.2f} h; "
              f"restricted {x['restricted_s_median']:.4f} / {x['restricted_s_max']:.2f} s, total {x['restricted_s_total']:.1f} s")
    print(f"  equal: {compared:,} restricted rows compared, {differing} differ; {record['seconds_wall']} s")


if __name__ == "__main__":
    main()
