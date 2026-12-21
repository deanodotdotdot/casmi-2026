"""A larger guard for the step-C refit (the manager's follow-up of 18 November 2026): GNPS timsTOF stress, never seen by
the ranker, folds 0 to 4. The first guard read the ensemble experiment's sample (150 PubChem-only, 150 annotated
answers, seed 0). The whole population (500 PubChem-only, 1,841 annotated) needs the two further checkpoints' cosines
of every candidate, which no cache holds (about 8 times the first sample's caches, over an hour per checkpoint here).
This adds a second sample, disjoint from the first: N more PubChem-only answers (seed 1), whose cosine caches of the
three checkpoints are built here; each set is run through the ranking stage end to end on them (library off, the
reading's inputs, GLACIER's stores read and what they lack simulated into this checkout's cache).

  subset N | caches CHECKPOINT | run SET | read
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
WORK = ROOT / "build" / "annotated_refit" / "guard2"
SUB = WORK / "formula_to_isomer"
FIRST = Path("/home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble/subsets/gnps_timstof_stress/molecules.txt")
RANKERS = Path("/home/dean/mass-spec/build/isomer_rank/ranker")
VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
REFIT = VENDOR + "-refit-c"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def cmd_subset(a):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import combined as C
    d = C.molecules(DS)
    first = set(FIRST.read_text().split())
    pool = d[~d.trained_on & d.fold.isin(["0", "1", "2", "3", "4"]) & d.klass.eq("pubchem_only")]
    ids = sorted(set(pool.index) - first)
    sel = sorted(np.random.default_rng(1).choice(ids, size=min(a.n, len(ids)), replace=False))
    src = C.TREE / DS / C.VIEW / "formula_to_isomer"
    SUB.mkdir(parents=True, exist_ok=True)
    keep = pa.array(sel, pa.string())
    for f in ("candidates.parquet", "molecules.parquet", "formulas.parquet"):
        names = pq.ParquetFile(src / f).schema_arrow.names
        t = pq.read_table(src / f, filters=pc.field("molecule_id").isin(sel) if "molecule_id" in names else None)
        pq.write_table(t, SUB / f)
    rec = json.loads((src / "record.json").read_text())
    rec["subset_of"] = {"path": str(src), "molecules": len(sel), "rule": "annotated_refit_guard2.py subset: never-seen PubChem-only answers of folds 0 to 4 "
                        "outside the first guard's sample, seed 1"}
    (SUB / "record.json").write_text(json.dumps(rec, indent=1) + "\n")
    (WORK / "molecules.txt").write_text("\n".join(sel) + "\n")
    log(f"{len(sel)} of {len(ids)} molecules outside the first sample ({len(pool)} never-seen PubChem-only answers in all)")


def cmd_caches(a):
    from pipeline.isomer_rank import cosine_cache
    import combined as C
    out = WORK / "cosines" / a.checkpoint
    if (out / "record.json").exists():
        log(f"{out} exists")
        return
    t0 = time.time()
    cosine_cache.build(None, candidates=SUB, spectra=C.spectra_file(DS), out=out, ranker=RANKERS / f"{a.checkpoint}.pt", threads=a.threads,
                       processes=a.processes, log=lambda s: log(f"[{a.checkpoint}] {s}"))
    log(f"{a.checkpoint} cache in {time.time() - t0:.0f} s")


def cmd_run(a):
    from pipeline.isomer_rank import REFERENCE_DIR, stage
    import combined as C
    out = WORK / "runs" / a.set
    stores = [d for d in C.STORES + [Path("/home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV")] if d.is_dir()]
    t0 = time.time()
    stage.run(SUB, C.spectra_file(DS), out, reference=None, hide=None, weights=a.set, cosines=[str(WORK / "cosines" / c) for c in ("sim67", "sim50", "final30")],
              threads=1, processes=a.processes, analogue_reference=REFERENCE_DIR, analogue_hide=C.TREE / DS / C.VIEW / "hide_noref.parquet", structures=None,
              simulations=stores, simulation_cache=C.CACHE, obtainable=ROOT / "build" / "isomer_rank" / "coconut_obtainable.parquet",
              log=lambda s: log(f"[{a.set[-30:]}] {s}"))
    log(f"{a.set}: stage {time.time() - t0:.0f} s")


def places(ranked: Path, ids) -> pd.DataFrame:
    import analogue_variants_read as AVR
    from pipeline.evaluation import catalog
    acc = catalog.answers(DS).groupby("case_id").metric_key.agg(set).to_dict()
    r = pd.read_parquet(ranked, columns=["molecule_id", "rank", "key"]).sort_values(["molecule_id", "rank"])
    by = {m: g.key.tolist() for m, g in r.groupby("molecule_id")}
    out = {}
    for c in ("twins", "noref"):
        prom = AVR.promoted(DS, c)
        col = {}
        for m in ids:
            a_ = acc.get(m, set())
            p = prom.get(m, [])
            pi = [i for i, k in enumerate(p) if k in a_]
            if pi:
                col[m] = pi[0] + 1
                continue
            ps = set(p)
            rest = [k for k in by.get(m, []) if k not in ps]
            j = next((i for i, k in enumerate(rest) if k in a_), None)
            col[m] = len(p) + j + 1 if j is not None else np.inf
        out[c] = pd.Series(col)
    return pd.DataFrame(out)


def cmd_read(a):
    import analogue_variants_read as AVR
    import annotated_refit as AR
    ids = (WORK / "molecules.txt").read_text().split()
    info = AVR.reading()
    info = info[info.dataset == DS].reindex(ids)
    pl = {"default": pd.DataFrame({c: info[f"place_ranker_glacier_fragments_analogues_{c}"].fillna(np.inf).to_numpy() for c in ("twins", "noref")}, index=ids),
          VENDOR: places(WORK / "runs" / VENDOR / "ranked.parquet", ids), REFIT: places(WORK / "runs" / REFIT / "ranked.parquet", ids)}
    # the first sample's places of the two sets (their stage captures) for the pooled reading
    first = json.loads((ROOT / "build" / "annotated_refit" / f"guard_{VENDOR}.json").read_text())
    out = {"second_sample": {"molecules": len(ids), "rows": []}, "first_sample_record": f"guard_{VENDOR}.json"}
    import combined as C
    d1 = C.molecules(DS)
    cap = {s: AR.stage_places(pd.read_parquet(AR.OUT / "captures" / f"S_{s}" / DS / "rows.parquet"), DS) for s in (VENDOR, REFIT)}
    ids1 = sorted(set(cap[VENDOR].index) & set(cap[REFIT].index))
    ids1 = [m for m in ids1 if d1.klass.get(m) == "pubchem_only"]
    info1 = AVR.reading()
    info1 = info1[info1.dataset == DS].reindex(ids1)
    pl1 = {"default": pd.DataFrame({c: info1[f"place_ranker_glacier_fragments_analogues_{c}"].fillna(np.inf).to_numpy() for c in ("twins", "noref")}, index=ids1),
           VENDOR: cap[VENDOR].loc[ids1], REFIT: cap[REFIT].loc[ids1]}
    for scope, P, n in (("second sample", pl, len(ids)), ("both samples, PubChem-only", {k: pd.concat([pl1[k], pl[k]]) for k in pl}, len(ids1) + len(ids))):
        for x_, y_ in ((VENDOR, "default"), (REFIT, "default"), (REFIT, VENDOR)):
            for c, lab in (("twins", "board-like"), ("noref", "no reference")):
                xx, yy = AVR.rr(P[x_][c].to_numpy()), AVR.rr(P[y_][c].to_numpy())
                lo, hi = AVR.boot(xx - yy)
                row = {"scope": scope, "set": x_, "against": y_, "condition": lab, "n": n, "against_mrr": round(float(yy.mean()), 4), "set_mrr": round(float(xx.mean()), 4),
                       "diff": round(float((xx - yy).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((xx > yy).sum()), "down": int((xx < yy).sum())}
                out["second_sample"]["rows"].append(row)
                log(f"{scope:28s} {x_[-22:]:22s} vs {y_[-22:]:22s} {lab:13s} n {n} {row['against_mrr']:.4f} -> {row['set_mrr']:.4f} {row['diff']:+.4f} "
                    f"[{lo:+.4f}, {hi:+.4f}] ({row['up']} up, {row['down']} down)")
    (WORK / "guard2.json").write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subset")
    s.add_argument("n", type=int)
    c = sub.add_parser("caches")
    c.add_argument("checkpoint")
    c.add_argument("--threads", type=int, default=1)
    c.add_argument("--processes", type=int, default=1)
    r = sub.add_parser("run")
    r.add_argument("set")
    r.add_argument("--processes", type=int, default=2)
    sub.add_parser("read")
    a = ap.parse_args()
    {"subset": cmd_subset, "caches": cmd_caches, "run": cmd_run, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    main()
