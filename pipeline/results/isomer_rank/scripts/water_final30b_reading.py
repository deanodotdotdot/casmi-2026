"""The default set of 21 November 2026 on the six evaluation datasets, against the default before it (the "vendor
set"), molecule by molecule. The new default is the vendor set with the checkpoint final30B in place of final30 and the
fragment term's water rule on; it was submitted (public board 0.425) and made the default with no reading, and this is
its first one.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/water_final30b_reading.py cache DATASET... [--threads N]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/water_final30b_reading.py run DATASET... [--processes N]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/water_final30b_reading.py read [DATASET...]

cache   final30B's cosine cache of the dataset's candidates (pipeline/isomer_rank/cosine_cache.py), into
        build/water_final30b_reading/cosines/final30B/<dataset>.
run     the ranking stage with the default set and the library off, on the inputs the vendor set's run of the dataset
        read: the capture of "Answers at places 2 to 25" names them (capture.json: the candidates, the spectra, the
        cosine caches of sim67 and sim50, the analogue term's inputs, npobt's table, GLACIER's stores). Into
        build/water_final30b_reading/runs/<dataset>. What GLACIER has to simulate goes to this checkout's cache.
read    each molecule's place of the first accepted answer under both sets, with the library off and under the two
        library conditions of pipeline_readings.py (`twins`: the query's own library twins hidden; `noref`: every
        reference spectrum of the molecule hidden), put together as that script does: formula-only's promoted candidates
        of the condition first, then the set's library-off order. The vendor set's order is the capture's run. Writes
        pipeline/results/isomer_rank/water_final30b_reading.json and .md, and per_molecule.parquet under build/.

Nothing is fitted or chosen here. CASMI 2022 transfer and CASMI 2017 are read once.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import RANKER_DIR  # noqa: E402
from pipeline.isomer_rank import weights as W  # noqa: E402

NEW = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "casmi2022_transfer", "casmi2017", "public_natural_products", "gnps_timstof_stress")
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017", "public_natural_products": "Public natural products",
         "gnps_timstof_stress": "GNPS timsTOF stress"}
EXTERNAL = ("casmi2022_transfer", "casmi2017")
ANSWERS_WORKTREE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build")
CAPTURES = ANSWERS_WORKTREE / "answers_at_places_2_to_25" / "capture"  # the vendor set's run of each dataset, library off, and its inputs
EXTRA_STORE = ANSWERS_WORKTREE / "glacier" / "cache" / "MH_35eV"  # what the capture of GNPS timsTOF stress simulated
BUILD = ROOT / "build" / "water_final30b_reading"
RESULTS = ROOT / "pipeline" / "results" / "isomer_rank"
CUT, BOOT = 25, 10000
CONDITIONS = ("nolib", "twins", "noref")


def inputs(dataset: str) -> dict:
    rec = json.loads((CAPTURES / dataset / "capture.json").read_text())
    if rec["weights_set"] != VENDOR or rec["library"] != "off":
        raise SystemExit(f"{CAPTURES / dataset} is not a capture of {VENDOR} with the library off")
    return rec["inputs"]


def cache_dir(dataset: str) -> Path:
    return BUILD / "cosines" / "final30B" / dataset


def cache(dataset: str, threads: int) -> None:
    out, inp = cache_dir(dataset), inputs(dataset)
    if (out / "record.json").exists():
        print(f"[{dataset}] final30B's cache is there: {out}", flush=True)
        return
    t0 = time.time()
    subprocess.run([sys.executable, "-I", str(ROOT / "pipeline" / "isomer_rank" / "cosine_cache.py"), "--candidates", inp["candidates"], "--spectra", inp["spectra"],
                    "--out", str(out), "--ranker", str(RANKER_DIR / "final30B.pt"), "--threads", str(threads), "--processes", str(threads)], check=True)
    print(f"[{dataset}] final30B's cache in {time.time() - t0:.0f} s", flush=True)


def run(dataset: str, processes: int) -> None:
    from pipeline.isomer_rank import stage
    if W.DEFAULT != NEW:
        raise SystemExit(f"the default set is {W.DEFAULT}, not {NEW}")
    out, inp = BUILD / "runs" / dataset, inputs(dataset)
    if (out / "record.json").exists():
        print(f"[{dataset}] the run is there: {out}", flush=True)
        return
    stores = [Path(d) for d in inp["simulations"]] + [EXTRA_STORE]
    t0 = time.time()
    stage.run(Path(inp["candidates"]), Path(inp["spectra"]), out, reference=None, hide=None, weights=None,
              cosines=[Path(inp["cosines"][0]), Path(inp["cosines"][1]), cache_dir(dataset)], threads=processes, processes=processes,
              analogue_reference=Path(inp["analogue_reference"]), analogue_hide=Path(inp["analogue_hide"]),
              structures=Path(inp["structures"]) if inp.get("structures") else None, simulations=[d for d in dict.fromkeys(stores) if d.is_dir()],
              simulation_cache=None, obtainable=Path(inp["obtainable"]), log=lambda s: print(f"[{dataset}] {s}", flush=True))
    print(f"[{dataset}] the stage ran in {time.time() - t0:.0f} s", flush=True)


def order(directory: Path, promoted_only: bool = False) -> dict:
    r = pq.read_table(directory / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    if promoted_only:
        r = r[r.promoted]
    return {m: g.key.tolist() for m, g in r.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False)}


def per_molecule(dataset: str) -> pd.DataFrame:
    inp = inputs(dataset)
    tree = Path(inp["candidates"]).parent  # the run tree of the candidates: formula-only's runs under the library conditions are beside them
    runs = {"vendor": CAPTURES / dataset / "stage", "new": BUILD / "runs" / dataset}
    for name, want in (("vendor", VENDOR), ("new", NEW)):
        rec = json.loads((runs[name] / "record.json").read_text())
        if rec["config"]["weights_set"] != want or rec["input"]["reference"] is not None:
            raise SystemExit(f"{runs[name]} is not a run of {want} with the library off")
        if Path(rec["input"]["candidates"]).resolve() != Path(inp["candidates"]).resolve():
            raise SystemExit(f"{runs[name]} read other candidates than {inp['candidates']}")
    promoted = {}
    for cond in ("twins", "noref"):
        d = tree / f"isomer_rank_formula_only_{cond}"
        rec = json.loads((d / "record.json").read_text())
        got = Path(rec["input"]["candidates"])
        got = got if got.is_absolute() else Path("/home/dean/mass-spec") / got
        if got.resolve() != Path(inp["candidates"]).resolve():
            raise SystemExit(f"{d} read other candidates than {inp['candidates']}")
        promoted[cond] = order(d, promoted_only=True)
    pop = catalog.population(dataset)
    pop = pop[pop.in_primary_denominator].set_index("case_id")
    accepted = catalog.answers(dataset).groupby("case_id").metric_key.agg(set).to_dict()
    d = pd.DataFrame(index=pop.index)
    d["dataset"] = dataset
    for name, directory in runs.items():
        nolib = order(directory)
        for cond in CONDITIONS:
            place = {}
            for m, keys in nolib.items():
                first = [] if cond == "nolib" else promoted[cond].get(m, [])
                seen = set(first)
                acc = accepted.get(m, ())
                place[m] = next((i + 1 for i, k in enumerate(first + [k for k in keys if k not in seen]) if k in acc), np.nan)
            p = pd.Series(place).reindex(d.index)
            d[f"place_{name}_{cond}"] = p
            d[f"rr_{name}_{cond}"] = (1 / p.where(p <= CUT)).fillna(0)
    d["trained_on"] = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
    d["reachable"] = pop.structure_availability.eq("independently_available")
    d["no_reference_left"] = pop.n_target_references_surviving.fillna(0) == 0
    d["pubchem_only"] = pop.pubchem_only
    d["fold"] = pop.fold
    return d


def paired(g: pd.DataFrame, cond: str, rng) -> dict:
    a, b = g[f"rr_vendor_{cond}"].to_numpy(float), g[f"rr_new_{cond}"].to_numpy(float)
    x = b - a
    if len(x) == 0:
        return {"molecules": 0}
    boot = rng.choice(x, (BOOT, len(x))).mean(1)
    pa_, pb = g[f"place_vendor_{cond}"], g[f"place_new_{cond}"]
    return {"molecules": int(len(x)), "vendor": round(float(a.mean()), 4), "new": round(float(b.mean()), 4), "difference": round(float(x.mean()), 4),
            "interval": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
            "better": int((x > 0).sum()), "worse": int((x < 0).sum()),
            "first_place_vendor": int((pa_ == 1).sum()), "first_place_new": int((pb == 1).sum())}


def groups(dataset: str, d: pd.DataFrame) -> dict:
    out = {"every molecule": d, "the ranker never saw": d[~d.trained_on], "the ranker was trained on": d[d.trained_on]}
    stratum = d[~d.trained_on & d.reachable & d.no_reference_left]
    out["never seen, no reference spectrum left"] = stratum
    out["never seen, no reference spectrum left, annotated answer"] = stratum[stratum.pubchem_only == False]  # noqa: E712
    return out


def read(datasets: list[str]) -> None:
    rng = np.random.default_rng(0)
    done = [ds for ds in datasets if (BUILD / "runs" / ds / "record.json").exists()]
    frames = {ds: per_molecule(ds) for ds in done}
    table = {ds: {g: {cond: paired(h, cond, rng) for cond in CONDITIONS} for g, h in groups(ds, d).items()} for ds, d in frames.items()}
    dev = [frames[ds] for ds in done if ds not in EXTERNAL]
    if len(dev) > 1:
        pooled = pd.concat(dev)
        table["the four development datasets together"] = {g: {cond: paired(h, cond, rng) for cond in CONDITIONS}
                                                           for g, h in list(groups("", pooled).items())[:3]}
    BUILD.mkdir(parents=True, exist_ok=True)
    pd.concat(frames.values()).to_parquet(BUILD / "per_molecule.parquet")
    rec = {"what": f"{NEW} (the default set since 21 November 2026) against {VENDOR} (the default before it), molecule by molecule: MRR@{CUT} of the "
                   "first accepted answer, the three-spectrum view",
           "conditions": {"nolib": "the library off", "twins": "the query's own library twins hidden", "noref": "every reference spectrum of the molecule hidden"},
           "interval": f"the 2.5% and 97.5% quantiles of the mean paired difference over {BOOT:,} resamples of the molecules",
           "datasets_read": done, "datasets_not_read": [ds for ds in datasets if ds not in done], "table": table}
    (RESULTS / "water_final30b_reading.json").write_text(json.dumps(rec, indent=1) + "\n")
    L = ["# The default set of 21 November 2026 on the evaluation datasets", "",
         f"`{NEW}` against the default before it, `{VENDOR}` (the \"vendor set\"), molecule by molecule. The new default is the vendor set with the checkpoint "
         "`final30B` in place of `final30` and the fragment term's water rule on. MRR@25 of the first accepted answer, the three-spectrum view. The interval is "
         f"the 95% bootstrap interval of the mean paired difference ({BOOT:,} resamples). Written by `scripts/water_final30b_reading.py read`; the numbers are "
         "in `water_final30b_reading.json`.", ""]
    for cond, text in (("nolib", "The library off"), ("twins", "The query's own library twins hidden"), ("noref", "Every reference spectrum of the molecule hidden")):
        L += [f"## {text}", "", "| dataset | molecules | group | vendor set | new default | difference | interval | better | worse | first place, vendor set | first place, new default |",
              "|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|"]
        for ds, gs in table.items():
            for g, v in gs.items():
                r = v[cond]
                if not r["molecules"]:
                    continue
                L.append(f"| {NAMES.get(ds, ds)} | {r['molecules']:,} | {g} | {r['vendor']:.4f} | {r['new']:.4f} | {r['difference']:+.4f} | "
                         f"[{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}] | {r['better']} | {r['worse']} | {r['first_place_vendor']} | {r['first_place_new']} |")
        L.append("")
    if rec["datasets_not_read"]:
        L += ["Not read yet: " + ", ".join(NAMES[ds] for ds in rec["datasets_not_read"]) + ".", ""]
    (RESULTS / "water_final30b_reading.md").write_text("\n".join(L))
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("cache", "run", "read"))
    ap.add_argument("datasets", nargs="*", default=list(DATASETS), choices=[*DATASETS, []])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--processes", type=int, default=12)
    a = ap.parse_args()
    datasets = a.datasets or list(DATASETS)
    if a.what == "read":
        read(datasets)
        return
    for ds in datasets:
        cache(ds, a.threads) if a.what == "cache" else run(ds, a.processes)


if __name__ == "__main__":
    main()
