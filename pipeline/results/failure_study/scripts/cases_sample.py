"""Draw the cases of the case reading: failures and successes of the default set, library off, from the capture re-runs
(cases_capture.py), with a fixed seed. Run after the three captures and before any case is read.

  .venv/bin/python -I pipeline/results/failure_study/scripts/cases_sample.py

The answer's place is the place of the first accepted answer key (catalog.answers' metric_key) in the full order of
the capture, so that a place beyond the first 100 candidates is known. Before drawing, the script checks that every
molecule's place within the first 100 equals the saved run's (the readings' per-molecule tables), and stops if not.

The draw (the study's task, 19 November 2026):
  - CASMI 2022 transfer, among the molecules the ranker never saw, reachable, with no reference spectrum left:
    12 failures with an annotated answer and 8 with a PubChem-only answer;
  - CASMI 2017: 8 failures, from the molecules the ranker never saw first;
  - Enveda natural products: 12 failures;
  - in each group two thirds from places 2 to 25 and one third from beyond place 25 (outside the first 100 included);
  - per dataset 4 successes (answer first) whose formula has at least 20 candidates of the molecule, from the same
    population as the failures.
A failure is an answer that is a candidate and is not first. Writes build/failure_study/cases/sample.csv and
places.csv (every molecule's place).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402

SEED = 20261119
CASES = ROOT / "build" / "failure_study" / "cases"
SET_COL = "place_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable"
READINGS = ROOT / "pipeline/results/evaluation/readings/exp-combined/per_molecule.csv"
ENVEDA_SAVED = Path("/home/dean/mass-spec/build/evaluation_runs/enveda_natural_products/up_to_3_spectra/per_molecule.parquet")
DATASETS = ("casmi2022_transfer", "casmi2017", "enveda_natural_products")


def places(ds: str) -> pd.DataFrame:
    t = pd.read_parquet(CASES / ds / "all.parquet", columns=["molecule_id", "key", "formula_key", "place", "shortlisted"])
    acc = catalog.answers(ds)[["case_id", "metric_key"]].rename(columns={"case_id": "molecule_id", "metric_key": "key"}).drop_duplicates()
    hit = t.merge(acc, on=["molecule_id", "key"])
    first = hit.sort_values("place").groupby("molecule_id").head(1).set_index("molecule_id")
    n_same = t.groupby(["molecule_id", "formula_key"]).size().rename("n_isomers").reset_index()
    first = first.reset_index().merge(n_same, on=["molecule_id", "formula_key"], how="left").set_index("molecule_id")
    n_cand = t.groupby("molecule_id").size().rename("n_candidates")
    out = pd.DataFrame(index=sorted(t.molecule_id.unique()))
    out["dataset"] = ds
    out["n_candidates"] = n_cand
    out["answer_key"] = first.key
    out["place"] = first.place
    out["answer_shortlisted"] = first.shortlisted
    out["n_isomers"] = first.n_isomers
    out.index.name = "molecule_id"
    return out


def main():
    rd = pd.read_csv(READINGS, low_memory=False).set_index(["dataset", "case_id"])
    env = pd.read_parquet(ENVEDA_SAVED)
    frames = []
    for ds in DATASETS:
        p = places(ds)
        saved = env[SET_COL + "_nolib"] if ds == "enveda_natural_products" else rd.loc[ds][SET_COL + "__set_nolib"]
        mine = p.place.where(p.place <= 100)
        both = pd.concat([mine.rename("mine"), saved.rename("saved")], axis=1)
        bad = both[~((both.mine == both.saved) | (both.mine.isna() & both.saved.isna()))]
        print(f"{ds}: {len(both)} molecules, places within the first 100 equal to the saved run's: {len(both) - len(bad)}; differ: {len(bad)}")
        if len(bad):
            print(bad.head(20))
            raise SystemExit("the capture does not reproduce the saved run")
        r = rd.loc[ds].reindex(p.index)
        p["trained_on"] = r.trained_on.astype(bool)
        p["pubchem_only"] = r.pubchem_only.astype(bool)
        p["no_reference_left"] = r.n_target_references_surviving.fillna(0) == 0
        p["reachable"] = r.reachable.astype(bool)
        frames.append(p)
    allp = pd.concat(frames).reset_index()
    allp["outcome"] = np.select([allp.place.isna(), allp.place == 1, allp.place <= 5, allp.place <= 25, allp.place <= 100],
                                ["not a candidate", "answer first", "places 2 to 5", "places 6 to 25", "in the first 100 but beyond place 25"],
                                "outside the first 100")
    allp.to_csv(CASES / "places.csv", index=False)

    rng = np.random.default_rng(SEED)
    picks = []

    def draw(pool: pd.DataFrame, n: int, label: str, role: str, order_pool: pd.DataFrame | None = None):
        """n molecules of `pool` (then of `order_pool` when the pool is short), drawn by the seeded generator."""
        ids = list(pool.sort_values("molecule_id").molecule_id)
        take = list(rng.choice(ids, size=min(n, len(ids)), replace=False)) if ids else []
        if len(take) < n and order_pool is not None:
            rest = sorted(set(order_pool.molecule_id) - set(take))
            take += list(rng.choice(rest, size=min(n - len(take), len(rest)), replace=False))
        print(f"  {label}: {len(take)} of {len(ids)}" + (f" (+ from the fallback pool)" if len(take) > min(n, len(ids)) else ""))
        for m in take:
            picks.append({"molecule_id": m, "group": label, "role": role})

    def failures(pop: pd.DataFrame, n: int, label: str, fallback: pd.DataFrame | None = None):
        near = round(n * 2 / 3)
        f = pop[pop.place.notna() & (pop.place > 1)]
        fb = None if fallback is None else fallback[fallback.place.notna() & (fallback.place > 1)]
        draw(f[f.place <= 25], near, label + ", places 2 to 25", "failure", None if fb is None else fb[fb.place <= 25])
        draw(f[f.place > 25], n - near, label + ", beyond place 25", "failure", None if fb is None else fb[fb.place > 25])

    def successes(pop: pd.DataFrame, label: str, fallback: pd.DataFrame | None = None):
        s = pop[(pop.place == 1) & (pop.n_isomers >= 20)]
        fb = None if fallback is None else fallback[(fallback.place == 1) & (fallback.n_isomers >= 20)]
        draw(s, 4, label + ", success with at least 20 isomers", "success", fb)

    a = allp[allp.dataset == "casmi2022_transfer"]
    stratum = a[~a.trained_on & a.reachable & a.no_reference_left]
    print(f"casmi2022_transfer stratum: {len(stratum)} ({(~stratum.pubchem_only).sum()} annotated, {stratum.pubchem_only.sum()} PubChem-only)")
    failures(stratum[~stratum.pubchem_only], 12, "CASMI 2022 transfer, annotated answer")
    failures(stratum[stratum.pubchem_only], 8, "CASMI 2022 transfer, PubChem-only answer")
    successes(stratum, "CASMI 2022 transfer")
    b = allp[allp.dataset == "casmi2017"]
    print(f"casmi2017: {len(b)} ({(~b.trained_on).sum()} never seen)")
    failures(b[~b.trained_on], 8, "CASMI 2017, never seen", fallback=b[b.trained_on])
    successes(b[~b.trained_on], "CASMI 2017, never seen", fallback=b[b.trained_on])
    c = allp[allp.dataset == "enveda_natural_products"]
    failures(c, 12, "Enveda natural products")
    successes(c, "Enveda natural products")

    s = pd.DataFrame(picks).merge(allp, on="molecule_id")
    s.insert(0, "case", [f"{'F' if r == 'failure' else 'S'}{(s.role.iloc[:i + 1] == r).sum():02d}" for i, r in enumerate(s.role)])
    s.to_csv(CASES / "sample.csv", index=False)
    print(s[["case", "dataset", "molecule_id", "group", "place", "n_isomers", "answer_shortlisted"]].to_string())


if __name__ == "__main__":
    main()
