"""GNPS timsTOF stress for the vendor set and step C (branch exp-combined-2, the manager's follow-up of 18 November 2026).

No cache holds the cosines of the two further checkpoints (sim50, final30) for GNPS timsTOF stress's 48.7 million
candidate rows, so the reading of the whole dataset needs them built first. This script measures that cost on a random
sample, and reads a random sample of the molecules the ranker never saw (folds 0 to 4), each set run through the ranking
stage end to end (library off; the reading's inputs; GLACIER's stores read, what they lack simulated into this
checkout's cache). A sample, not the dataset's reading.

  subset NAME N [--seed S]                       N molecules drawn at random from the never-seen molecules of folds 0 to 4
  caches NAME CHECKPOINT [--threads T] [--processes P]   the checkpoint's cosine cache of the sample (timed)
  run NAME SET [--processes P]                   the set through the stage on the sample (timed)
  read NAME                                      board-like and no-reference places, paired against the default and the vendor set
  cost NAME                                      the measured seconds, extrapolated to the whole dataset

Writes build/combined_2/gnps/NAME/ and, for `read` and `cost`, pipeline/results/isomer_rank/combined_2_gnps_NAME.json;
`subset` also writes the molecule list to pipeline/results/isomer_rank/combined_2_gnps_NAME_molecules.txt.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DS = "gnps_timstof_stress"
RESULTS = ROOT / "pipeline" / "results" / "isomer_rank"
RANKERS = Path("/home/dean/mass-spec/build/isomer_rank/ranker")
SIM67_FULL = Path("/home/dean/mass-spec/build/evaluation_cosines/sim67") / DS  # the whole dataset's sim67 cache (exists)
VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
STEP_C = VENDOR + "-refit-c"
EXTRA_CACHES = [Path("/home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV"),
                Path("/home/dean/mass-spec-exp-annotated-refit/build/glacier/cache/MH_35eV")]  # read only


def work(name: str) -> Path:
    return ROOT / "build" / "combined_2" / "gnps" / name


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def cmd_subset(a):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import combined as C
    d = C.molecules(DS)
    pool = d[~d.trained_on & d.fold.isin(["0", "1", "2", "3", "4"])]
    ids = sorted(pool.index)
    sel = sorted(np.asarray(ids)[np.random.default_rng(a.seed).permutation(len(ids))[a.skip:a.skip + a.n]].tolist())  # parts of one permutation
    w = work(a.name)
    sub = w / "formula_to_isomer"
    sub.mkdir(parents=True, exist_ok=True)
    src = C.TREE / DS / C.VIEW / "formula_to_isomer"
    for f in ("candidates.parquet", "molecules.parquet", "formulas.parquet"):
        names = pq.ParquetFile(src / f).schema_arrow.names
        t = pq.read_table(src / f, filters=pc.field("molecule_id").isin(sel) if "molecule_id" in names else None)
        pq.write_table(t, sub / f)
    rec = json.loads((src / "record.json").read_text())
    rec["subset_of"] = {"path": str(src), "molecules": len(sel), "rule": f"combined_2_gnps.py subset: {len(sel)} of the {len(ids)} molecules of folds 0 to 4 "
                        f"that the ranker never saw: positions {a.skip} to {a.skip + a.n - 1} of a random permutation (numpy default_rng({a.seed}))"}
    (sub / "record.json").write_text(json.dumps(rec, indent=1) + "\n")
    (w / "molecules.txt").write_text("\n".join(sel) + "\n")
    (RESULTS / f"combined_2_gnps_{a.name}_molecules.txt").write_text("\n".join(sel) + "\n")
    k = pool.reindex(sel).klass.value_counts().to_dict()
    log(f"{len(sel)} of {len(ids)} never-seen molecules of folds 0 to 4 (seed {a.seed}); classes {k}")


def cmd_caches(a):
    from pipeline.isomer_rank import cosine_cache
    import combined as C
    w = work(a.name)
    out = w / "cosines" / a.checkpoint
    if (out / "record.json").exists():
        log(f"{out} exists")
        return
    t0 = time.time()
    cosine_cache.build(None, candidates=w / "formula_to_isomer", spectra=C.spectra_file(DS), out=out, ranker=RANKERS / f"{a.checkpoint}.pt",
                       threads=a.threads, processes=a.processes, log=lambda s: log(f"[{a.checkpoint}] {s}"))
    s = time.time() - t0
    t = w / "timing.json"
    old = json.loads(t.read_text()) if t.exists() else {}
    old[f"cache_{a.checkpoint}"] = {"seconds": round(s, 1), "threads": a.threads, "processes": a.processes}
    t.write_text(json.dumps(old, indent=1) + "\n")
    log(f"{a.checkpoint} cache in {s:.0f} s")


def cmd_run(a):
    from pipeline.isomer_rank import REFERENCE_DIR, stage
    import combined as C
    w = work(a.name)
    out = w / "runs" / a.set
    stores = [d for d in C.STORES + EXTRA_CACHES if d.is_dir()]
    lines = []

    def lg(s):
        lines.append(s)
        log(f"[{a.set[-24:]}] {s}")
    t0 = time.time()
    stage.run(w / "formula_to_isomer", C.spectra_file(DS), out, reference=None, hide=None, weights=a.set,
              cosines=[str(w / "cosines" / c) for c in ("sim67", "sim50", "final30")], threads=1, processes=a.processes,
              analogue_reference=REFERENCE_DIR, analogue_hide=C.TREE / DS / C.VIEW / "hide_noref.parquet", structures=None,
              simulations=[str(d) for d in stores], simulation_cache=C.CACHE, obtainable=ROOT / "build" / "isomer_rank" / "coconut_obtainable.parquet",
              log=lg)
    s = time.time() - t0
    t = w / "timing.json"
    old = json.loads(t.read_text()) if t.exists() else {}
    old[f"run_{a.set}"] = {"seconds": round(s, 1), "processes": a.processes, "glacier_lines": [x for x in lines if "GLACIER" in x],
                           "timing_s": json.loads((out / "record.json").read_text()).get("timing_s")}
    t.write_text(json.dumps(old, indent=1) + "\n")
    log(f"{a.set}: stage {s:.0f} s")


def cmd_read(a):
    import analogue_variants_read as AVR
    import annotated_refit_guard2 as G
    import combined as C
    parts = {p: (work(p) / "molecules.txt").read_text().split() for p in a.parts}
    ids = [m for p in a.parts for m in parts[p]]
    info = AVR.reading()
    info = info[info.dataset == DS].reindex(ids)
    pl = {"default": pd.DataFrame({c: info[f"place_ranker_glacier_fragments_analogues_{c}"].fillna(np.inf).to_numpy() for c in ("twins", "noref")}, index=ids)}
    for s in (VENDOR, STEP_C):
        pl[s] = pd.concat([G.places(work(p) / "runs" / s / "ranked.parquet", parts[p]) for p in a.parts]).reindex(ids)
    d = C.molecules(DS).reindex(ids)
    out = {"what": "a random sample of GNPS timsTOF stress's never-seen molecules of folds 0 to 4, not the dataset's reading",
           "parts": {p: len(v) for p, v in parts.items()}, "molecules": len(ids), "classes": d.klass.value_counts().to_dict(), "rows": []}
    for klass in ("all", "annotated", "pubchem_only"):
        sel = np.ones(len(ids), bool) if klass == "all" else d.klass.eq(klass).to_numpy()
        for x_, y_ in ((VENDOR, "default"), (STEP_C, "default"), (STEP_C, VENDOR)):
            for c, lab in (("twins", "board-like"), ("noref", "no reference left")):
                xx, yy = AVR.rr(pl[x_][c].to_numpy()[sel]), AVR.rr(pl[y_][c].to_numpy()[sel])
                lo, hi = AVR.boot(xx - yy)
                r = {"answers": klass, "set": x_, "against": y_, "condition": lab, "n": int(sel.sum()), "against_mrr": round(float(yy.mean()), 4),
                     "set_mrr": round(float(xx.mean()), 4), "diff": round(float((xx - yy).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                     "up": int((xx > yy).sum()), "down": int((xx < yy).sum())}
                out["rows"].append(r)
                log(f"{klass:12s} {x_[-26:]:26s} vs {y_[-26:]:26s} {lab:17s} n {r['n']:4d} {r['against_mrr']:.4f} -> {r['set_mrr']:.4f} "
                    f"{r['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] ({r['up']} up, {r['down']} down)")
    f = RESULTS / f"combined_2_gnps_{a.name}.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old["reading"] = out
    f.write_text(json.dumps(old, indent=1) + "\n")


def cmd_cost(a):
    """The sample's measured seconds, scaled to the whole dataset: the caches by distinct keys (the structures embedded),
    the stage runs by molecules; sim67's cache of the whole dataset exists and is not counted."""
    w = work(a.name)
    t = json.loads((w / "timing.json").read_text())
    full = json.loads((SIM67_FULL / "record.json").read_text())["counts"]
    keys_s = json.loads((w / "cosines" / "sim50" / "record.json").read_text())["counts"]["distinct_keys"]
    n = len((w / "molecules.txt").read_text().split())
    k = full["distinct_keys"] / keys_s
    m = 8033 / n
    caches = {c: t[f"cache_{c}"]["seconds"] * k for c in ("sim50", "final30")}
    cpu_caches = {c: caches[c] * (t[f"cache_{c}"]["threads"] + t[f"cache_{c}"]["processes"]) for c in caches}
    runs = {s: t[f"run_{s}"]["seconds"] * m for s in (VENDOR, STEP_C) if f"run_{s}" in t}
    cpu_runs = {s: runs[s] * t[f"run_{s}"]["processes"] for s in runs}
    res = {"sample_molecules": n, "sample_distinct_keys": keys_s, "dataset_molecules": 8033, "dataset_distinct_keys": full["distinct_keys"],
           "measured": t, "scale": {"caches_by_distinct_keys": round(k, 2), "runs_by_molecules": round(m, 2)},
           "estimated_wall_s": {**{f"cache_{c}": round(v) for c, v in caches.items()}, **{f"run_{s}": round(v) for s, v in runs.items()}},
           "estimated_cpu_hours": round((sum(cpu_caches.values()) + sum(cpu_runs.values())) / 3600, 1),
           "note": "wall seconds at the sample's parallelism (threads + processes counted as CPUs); the sample's GLACIER share of new "
                   "structures may differ from the whole dataset's; sim67's whole-dataset cache exists and is not counted"}
    log(json.dumps(res["estimated_wall_s"]) + f" cpu-hours {res['estimated_cpu_hours']}")
    f = RESULTS / f"combined_2_gnps_{a.name}.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old["cost"] = res
    f.write_text(json.dumps(old, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subset")
    s.add_argument("name")
    s.add_argument("n", type=int)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--skip", type=int, default=0, help="start at this position of the permutation (a further part of one sample)")
    c = sub.add_parser("caches")
    c.add_argument("name")
    c.add_argument("checkpoint")
    c.add_argument("--threads", type=int, default=6)
    c.add_argument("--processes", type=int, default=2)
    r = sub.add_parser("run")
    r.add_argument("name")
    r.add_argument("set")
    r.add_argument("--processes", type=int, default=8)
    x = sub.add_parser("read")
    x.add_argument("name", help="the reading's name")
    x.add_argument("parts", nargs="+", help="the subsets read together (parts of one permutation)")
    x = sub.add_parser("cost")
    x.add_argument("name")
    a = ap.parse_args()
    {"subset": cmd_subset, "caches": cmd_caches, "run": cmd_run, "read": cmd_read, "cost": cmd_cost}[a.cmd](a)


if __name__ == "__main__":
    main()
