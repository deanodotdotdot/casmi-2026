"""A reading of the default set with the batch-analogue term on (neighbour_default_set.py) against the default set, with
the library off, on the evaluation datasets that have a saved run of the default set.

  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/isomer_rank/scripts/neighbour_default_reading.py run DATASET [--processes 6]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/neighbour_default_reading.py read

`run` runs the ranking stage on the saved run's own inputs (the capture's stage_inputs, pipeline/evaluation/
answers_at_places_2_to_25/capture.py) with the new set, the run's molecules being the batch, and writes each molecule's
place of its best-placed accepted answer among all candidates to build/neighbour_default/<dataset>/places.parquet.
`read` sets those places beside the default set's (the dataset "Answers at places 2 to 25", all_molecules.parquet) and
prints the paired difference of MRR@25 per dataset with a 95 % bootstrap interval. Nothing is fitted. CASMI 2022
transfer and CASMI 2017 are the external check: read once.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import OUT  # noqa: E402

NEW = "ranker-mean-of-three-glacier-fragments-substructure-batch-npshare-before-obtainable"
B = OUT / "neighbour_default"
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "casmi2022_transfer", "casmi2017")
DEV = {"0", "1", "2", "3", "4"}


def cmd_run(a) -> None:
    from pipeline.evaluation import catalog
    from pipeline.evaluation.answers_at_places_2_to_25 import DEFAULT_INPUTS
    from pipeline.evaluation.answers_at_places_2_to_25 import capture as C
    from pipeline.isomer_rank import stage
    out = B / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    args = C.stage_inputs(json.loads(Path(DEFAULT_INPUTS).read_text())["datasets"][a.dataset])
    cap: dict = {}
    log = lambda s: print(f"[{a.dataset}] {s}", flush=True)  # noqa: E731
    with C.watching(cap):
        stage.run(args["candidates"], args["spectra"], out / "stage", reference=None, hide=None, weights=NEW, cosines=args["cosines"],
                  threads=a.processes, processes=a.processes, analogue_reference=args["analogue_reference"], analogue_hide=args["analogue_hide"],
                  structures=args["structures"], simulations=args["simulations"], simulation_cache=args["simulation_cache"],
                  obtainable=args["obtainable"], log=log)
    c = pq.read_table(args["candidates"] / "candidates.parquet", columns=["molecule_id", "key"])
    mol = np.asarray(cap["mol"])
    if c.num_rows != len(mol):
        raise SystemExit("the stage dropped duplicate keys: the reading assumes none")
    code, names = C.molecule_codes(c.column("molecule_id"))
    place = C.places(mol, np.asarray(cap["perm"]))
    accepted = catalog.answers(a.dataset).groupby("case_id").metric_key.agg(set).to_dict()
    ans = C.answer_rows(code, names, c.column("key"), accepted)
    best = pd.Series(place[ans]).groupby(names[code[ans]]).min()
    s = pq.read_table(args["spectra"], columns=["molecule_id", "adduct"]).to_pandas()
    mh = set(s.molecule_id[s.adduct == "[M+H]+"])
    t = pd.DataFrame({"molecule_id": best.index, "place_new": best.values})
    t["has_mh"] = t.molecule_id.isin(mh)
    t.to_parquet(out / "places.parquet")
    pd.DataFrame({"molecule_id": sorted(mh)}).to_parquet(out / "has_mh.parquet")
    log(f"wrote {out / 'places.parquet'}: {len(t):,} molecules with an answer among the candidates")


def rr(place) -> np.ndarray:
    p = np.asarray(place, float)
    return np.where(np.isfinite(p) & (p <= 25), 1.0 / np.where(np.isfinite(p) & (p > 0), p, 1.0), 0.0)


def line(name: str, g: pd.DataFrame, rng) -> str:
    if not len(g):
        return f"  {name}: no molecules"
    d = g.rr_new.to_numpy() - g.rr_old.to_numpy()
    boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (f"  {name}: n {len(g):,} | default {g.rr_old.mean():.4f} | with the term {g.rr_new.mean():.4f} | difference {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | "
            f"better {int((d > 0).sum())} / worse {int((d < 0).sum())} | first guess gained {int(((g.place_new == 1) & (g.place != 1)).sum())}, lost {int(((g.place == 1) & (g.place_new != 1)).sum())}")


def cmd_read(a) -> None:
    from pipeline.evaluation import answers_at_places_2_to_25 as A
    allm = pd.read_parquet(A.directory() / "all_molecules.parquet")
    rng = np.random.default_rng(0)
    for ds in DATASETS:
        f = B / ds / "places.parquet"
        if not f.exists():
            print(f"{ds}: not run")
            continue
        new = pd.read_parquet(f)
        mh = set(pd.read_parquet(B / ds / "has_mh.parquet").molecule_id)
        g = allm[allm.source_dataset == ds].merge(new[["molecule_id", "place_new"]], on="molecule_id", how="left")
        g["rr_old"], g["rr_new"] = rr(g.place), rr(g.place_new)
        g["has_mh"] = g.molecule_id.isin(mh)
        mismatch = int((g.place.notna() != g.place_new.notna()).sum())
        external = ds.startswith("casmi")
        print(f"{ds} ({'the external check, read once' if external else 'development'}; library off; {mismatch} molecules with an answer in one run only)")
        d = g if external else g[g.fold.astype(str).isin(DEV)]
        print(line("all" if external else "folds 0 to 4", d, rng))
        print(line("never seen by the ranker", d[~d.trained_on.astype(bool)], rng))
        print(line("with an [M+H]+ spectrum", d[d.has_mh], rng))
        print(line("never seen, with an [M+H]+ spectrum", d[d.has_mh & ~d.trained_on.astype(bool)], rng))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("dataset", choices=DATASETS)
    r.add_argument("--processes", type=int, default=6)
    sub.add_parser("read")
    a = ap.parse_args()
    {"run": cmd_run, "read": cmd_read}[a.cmd](a)
