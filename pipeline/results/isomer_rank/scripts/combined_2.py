"""Branch exp-combined-2 (combined_2.md): the one optional set, the step-C set with the entropy library rule.

The step-C set `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c`
(annotated_refit.md) and the library rule of `...-obtainable-library-entropy` (library_recall.md: the entropy
similarity in place of the cosine, cut 0.61) were each read once on the external check. This script joins them without
any fit: the step-C set entry for entry, with the library rule's two constants copied from the library-entropy set's
file. It then reads the new set once on CASMI 2022 transfer and CASMI 2017 with library_recall.py's harness (the stage's
library rule is not read by pipeline_readings.py, library_recall.md "Limits"):

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined_2.py write-set
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined_2.py end-to-end timsbench_plant_standards enveda_natural_products
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined_2.py external

Inputs (read only, never written): library_recall.py's pairs of every candidate with a reference key (copied from
branch exp-library-recall's build/library_recall/pairs/ into this checkout's build/library_recall/pairs/), the
library-off orders of the stage runs of this branch's reading (build/evaluation_runs/branches/exp-combined-2/), the
strata of the pubchem-only-share reading (library_recall.TREE). Writes combined_2_*.json beside combined_2.md.
"""
from __future__ import annotations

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

import library_recall as LR  # noqa: E402

LR.OUT = ROOT / "build" / "library_recall"  # this checkout's copy of the pairs
DEFAULT = LR.DEFAULT
VENDOR = LR.VENDOR
STEP_C = VENDOR + "-refit-c"
LIB_ENTROPY = VENDOR + "-library-entropy"
NEW_SET = STEP_C + "-library-entropy"
VIEW = LR.VIEW
HERE_TREE = ROOT / "build" / "evaluation_runs" / "branches" / "exp-combined-2"
REFIT_TREE = Path("/home/dean/mass-spec-exp-annotated-refit/build/evaluation_runs/branches/exp-annotated-refit")  # read only
RESULTS = ROOT / "pipeline" / "results" / "isomer_rank"

EXPECTATION = (
    "Written on 18 November 2026 before any reading of the new set, after the identity checks. The library rule acts before "
    "the scored order: a candidate it promotes goes first whatever its score, so the new set's places differ from step C's "
    "only where the entropy rule promotes a different set of candidates than the cosine rule. library_recall.md measured that "
    "difference over the vendor set's order: on CASMI 2022 transfer key row +0.003 [-0.000, +0.007], PubChem-only +0.000, "
    "whole dataset +0.004, reference left (94) +0.012; CASMI 2017 whole dataset +0.003, never seen with no reference left "
    "(20) -0.035. Expected: against step C, each row moves by about those amounts (within +-0.01, every interval holding "
    "zero, but CASMI 2017's 20 never-seen molecules, which may lose a few hundredths again); against the default, about step "
    "C's rows plus those amounts: key row about +0.126, PubChem-only about +0.000, whole dataset about +0.053, CASMI 2017 "
    "about +0.065. Forecast by the repository's rule about 0.442 to 0.481, the same as step C's within the board's noise. "
    "Whatever it reads, the set is reported as read; it is not proposed as the default.")


def write_set(a) -> Path:
    """The step-C set entry for entry, with library_similarity and library_cutoff copied from the library-entropy set's
    file (no number typed, no fit)."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    c = json.loads(W.set_file(STEP_C).read_text())
    lib = json.loads(W.set_file(LIB_ENTROPY).read_text())
    block = {k: v for k, v in c.items() if k != "provenance"}
    for k in ("library_similarity", "library_cutoff"):
        block[k] = lib[k]
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/combined_2.py write-set (no number typed, no fit)",
        "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(), "page": "pipeline/results/isomer_rank/combined_2.md",
        "of": f"{STEP_C}, entry for entry as recorded (its own provenance holds how its weights were fitted: annotated_refit.md)",
        "step": c["provenance"]["step"],  # its own lambda and b are step C's (annotated_refit.md), as the tests of the sets ask
        "library_rule": f"library_similarity and library_cutoff copied from {LIB_ENTROPY} (library_recall.md: the entropy similarity "
                        "in place of the cosine, the cut chosen on the development folds over the vendor set's order)",
        "decision": "a candidate set, not the default (combined_2.md)"}
    path = W.set_file(NEW_SET)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path}")
    return path


def run_path(tree: Path, ds: str, name: str, treated: bool = True) -> Path:
    return tree / ds / VIEW / f"isomer_rank_{name.replace('-', '_')}{'__set' if treated else ''}_nolib" / "ranked.parquet"


_original_order_table = LR.order_table


def order_table(ds: str, which: str) -> pd.DataFrame:
    """library_recall's order table, with the step-C set's library-off order (this branch's stage run) as well; the
    vendor set's order on a development dataset is this branch's stage run too (the harness's capture is not here)."""
    if which == "stepc" or (which == "vendor" and ds not in LR.EXTERNAL):
        import pyarrow.parquet as pq
        from pipeline.evaluation import catalog
        path = run_path(HERE_TREE, ds, STEP_C if which == "stepc" else VENDOR)
        r = pq.read_table(path, columns=["molecule_id", "rank", "key"]).to_pandas().rename(columns={"rank": "lo_rank"})
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        r["accepted"] = [k in acc.get(m, ()) for m, k in zip(r.molecule_id, r.key)]
        return r
    return _original_order_table(ds, which)


LR.order_table = order_table


def cut_of_rule() -> float:
    from pipeline.isomer_rank import weights as W
    return float(json.loads(W.set_file(NEW_SET).read_text())["library_cutoff"])


def end_to_end(a) -> None:
    """The new set through the ranking stage itself, the library on with the twins hidden (board-like), against the
    harness's places of the entropy rule at the set's cut over the step-C set's library-off order, molecule by molecule
    (library_recall.py end-to-end with the step-C order). Development datasets only."""
    from pipeline.isomer_rank import REFERENCE_DIR, stage
    import combined as C
    cut = cut_of_rule()
    res = {}
    for ds in a.datasets:
        if ds in LR.EXTERNAL:
            raise SystemExit("end-to-end reads development datasets only")
        run = LR.TREE / ds / VIEW
        o = ROOT / "build" / "combined_2" / "end_to_end" / ds
        if not (o / "ranked.parquet").exists():
            cos = [str(C.MAIN / "build/evaluation_cosines/sim67" / ds), str(C.ENS / "cosines_full/sim50" / ds), str(C.ENS / "cosines_full/final30" / ds)]
            stores = [str(d) for d in C.STORES + [LR.COMBINED_CACHE, REFIT_TREE.parents[2] / "glacier" / "cache" / "MH_35eV"] if d.is_dir()]
            spectra = json.loads((run / f"isomer_rank_{DEFAULT.replace('-', '_')}_nolib" / "record.json").read_text())["input"]["spectra"]
            stage.run(run / "formula_to_isomer", spectra, o, reference=REFERENCE_DIR, hide=run / "hide_twins.parquet", weights=NEW_SET, cosines=cos,
                      threads=1, processes=a.processes, analogue_reference=REFERENCE_DIR, analogue_hide=run / "hide_noref.parquet", structures=None,
                      simulations=stores, simulation_cache=ROOT / "build" / "glacier" / "cache" / "MH_35eV", log=lambda s_: None)
        import pyarrow.parquet as pq
        from pipeline.evaluation import catalog
        r = pq.read_table(o / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        r = r[[k in acc.get(m, ()) for m, k in zip(r.molecule_id, r.key)]]
        st = r.groupby("molecule_id")["rank"].min()
        mols = LR.dev_mols(ds, False)
        R = LR.Reading(ds, "twins", "stepc", mols)
        pr, key = LR.variant_promote(R, "c1_mean_entropy", cut)
        h = R.places(pr, key)
        s_ = st.reindex(mols).fillna(np.inf).to_numpy()
        same = int((R.rr(s_) == R.rr(h)).sum())
        res[ds] = {"molecules": len(mols), "same_reciprocal_rank": same, "mrr_stage": round(float(R.rr(s_).mean()), 4),
                   "mrr_harness": round(float(R.rr(h).mean()), 4), "stage_record": str(o / "record.json"),
                   "library_seconds": json.loads((o / "record.json").read_text()).get("timing_s", {}).get("library")}
        print(f"[{ds}] end to end: {res[ds]}")
    f = RESULTS / "combined_2_end_to_end.json"
    f.write_text(json.dumps({"set": NEW_SET, "cut": cut, "datasets": res}, indent=1) + "\n")


def external(a) -> None:
    """The new set read once on CASMI 2022 transfer and CASMI 2017, board-like, paired by molecule against the default,
    the vendor set, step C and the library-entropy set (each with its own library rule over its own library-off order);
    the default's, the vendor set's and step C's places checked against their recorded places first."""
    cut = cut_of_rule()
    out = {"set": NEW_SET, "cut": cut, "expectation_written_before": EXPECTATION, "datasets": {}}
    for ds in LR.EXTERNAL:
        dm = LR.dataset_molecules(ds)
        mols = sorted(dm.index)
        Rd = LR.Reading(ds, "twins", "default", mols)
        Rv = LR.Reading(ds, "twins", "vendor", mols)
        Rc = LR.Reading(ds, "twins", "stepc", mols)
        rule = lambda R: R.rr(R.places(R.promote("a_mean_cos", LR.RULE_CUT), R.F.a_mean_cos.to_numpy()))  # noqa: E731
        ent = lambda R: R.rr(R.places(*LR.variant_promote(R, "c1_mean_entropy", cut)))  # noqa: E731
        base = {"default": rule(Rd), "vendor set": rule(Rv), "step C": rule(Rc), "library-entropy set": ent(Rv)}
        new = ent(Rc)
        # the baselines against their recorded places (the readings' per-molecule tables)
        rec = {}
        pmd = LR.dataset_molecules(ds).reindex(mols)
        rec["default"] = pmd["place_ranker_glacier_fragments_analogues_twins"].fillna(np.inf).to_numpy()
        pmv = pd.read_parquet(LR.COMBINED_TREE / ds / VIEW / "per_molecule.parquet")
        pmv = pmv.set_index("case_id") if "case_id" in pmv.columns else pmv
        rec["vendor set"] = pmv.reindex(mols)[f"place_{VENDOR.replace('-', '_')}__set_twins"].fillna(np.inf).to_numpy()
        pmc = pd.read_parquet(REFIT_TREE / ds / VIEW / "per_molecule.parquet")
        pmc = pmc.set_index("case_id") if "case_id" in pmc.columns else pmc
        rec["step C"] = pmc.reindex(mols)[f"place_{STEP_C.replace('-', '_')}__set_twins"].fillna(np.inf).to_numpy()
        check = {k: int((Rd.rr(v) == base[k]).sum()) for k, v in rec.items()}
        check["molecules"] = len(mols)
        lib_rec = json.loads((RESULTS / "library_recall_external_c1_mean_entropy.json").read_text())["datasets"][ds]["rows"]
        d = dm.reindex(mols)
        never = (~d.trained_on & d.reachable & d.no_reference_left).to_numpy()
        ann, pub = d.klass.eq("annotated").to_numpy(), d.klass.eq("pubchem_only").to_numpy()
        refl = ~d.no_reference_left.to_numpy(bool)
        allm = np.ones(len(mols), bool)
        if ds == "casmi2022_transfer":
            strata = [("key row: never seen, no reference spectrum left, annotated answer", never & ann),
                      ("PubChem-only answers of the same stratum", never & pub), ("the whole stratum (never seen, no reference spectrum left)", never),
                      ("whole dataset", allm), ("reference left (twins hidden)", refl)]
        else:
            strata = [("whole dataset", allm), ("never seen, no reference spectrum left", never), ("reference left (twins hidden)", refl)]
        rows = []
        for lab, sel in strata:
            r = {"row": lab, "n": int(sel.sum()), "levels": {k: round(float(v[sel].mean()), 4) for k, v in base.items()},
                 "new set": round(float(new[sel].mean()), 4)}
            for k, b in base.items():
                dd = new[sel] - b[sel]
                lo, hi = LR.boot(dd)
                r[f"vs {k}"] = {"diff": round(float(dd.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((dd > 0).sum()), "down": int((dd < 0).sum())}
            lr_row = next((x for x in lib_rec if x["row"].split(" (")[0] == lab.split(" (")[0]), None)
            r["library-entropy set level as recorded"] = None if lr_row is None else lr_row["variant"]
            rows.append(r)
            print(f"[{ds}] {lab[:60]:60s} n {r['n']:4d} new {r['new set']:.4f} " + " ".join(
                f"vs {k} {r['vs ' + k]['diff']:+.4f} [{r['vs ' + k]['lo']:+.4f}, {r['vs ' + k]['hi']:+.4f}]" for k in base))
        pr, _ = LR.variant_promote(Rc, "c1_mean_entropy", cut)
        rp = Rc.promote("a_mean_cos", LR.RULE_CUT)
        ansv = Rc.F.answer.to_numpy()
        out["datasets"][ds] = {"baselines_reproduced": check, "rows": rows,
                               "promotions": {"entropy rule": {"true": int((pr & ansv).sum()), "wrong": int((pr & ~ansv).sum())},
                                              "cosine rule": {"true": int((rp & ansv).sum()), "wrong": int((rp & ~ansv).sum())}}}
        print(f"[{ds}] baselines reproduced: {check}")
    key = out["datasets"]["casmi2022_transfer"]["rows"][0]["vs default"]["diff"]
    out["forecast"] = {"repository_rule": {"low": round(0.409 + 0.26 * key, 3), "high": round(0.409 + 0.57 * key, 3)},
                       "what": "the board has moved by 0.26 to 0.57 of the key row's gain against the default, from 0.409"}
    print(f"forecast: {out['forecast']}")
    (RESULTS / "combined_2_external.json").write_text(json.dumps(out, indent=1) + "\n")


def cells(a) -> None:
    """The follow-up's cells from the branch's reading (readings/exp-combined-2/per_molecule.csv): the vendor set and
    step C against the default, and step C against the vendor set, paired by molecule, board-like (twins hidden, a
    structure only the libraries hold scored 0) and with no reference left, on every molecule and on those the ranker
    never saw (trained_on false)."""
    d = pd.read_csv(ROOT / "pipeline/results/evaluation/readings/exp-combined-2/per_molecule.csv", low_memory=False)
    d = d[d.view == VIEW]
    lab = {"default": DEFAULT, "vendor set": VENDOR, "step C": STEP_C}
    col = {k: v.replace("-", "_") + ("" if k == "default" else "__set") for k, v in lab.items()}
    out = {"what": "combined_2.md, the follow-up: cells of the branch's reading", "rows": []}
    for ds in a.datasets:
        x = d[d.dataset == ds]
        reach = x.reachable.fillna(False).astype(bool).to_numpy()
        seen = x.trained_on.fillna(False).astype(bool).to_numpy()
        for who, sel in (("every molecule", np.ones(len(x), bool)), ("never seen by the ranker", ~seen)):
            for cond, cname in (("twins", "board-like"), ("noref", "no reference left")):
                p = {k: x[f"place_{c}_{cond}"].fillna(np.inf).to_numpy(float)[sel] for k, c in col.items()}
                rr = {k: np.where(reach[sel] & (v <= 25), 1.0 / np.where(np.isfinite(v), v, 1.0), 0.0) for k, v in p.items()}
                for s_, b_ in (("vendor set", "default"), ("step C", "default"), ("step C", "vendor set")):
                    dd = rr[s_] - rr[b_]
                    lo, hi = LR.boot(dd)
                    out["rows"].append({"dataset": ds, "molecules": who, "condition": cname, "n": int(sel.sum()), "set": s_, "against": b_,
                                        "against_mrr": round(float(rr[b_].mean()), 4), "set_mrr": round(float(rr[s_].mean()), 4),
                                        "diff": round(float(dd.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                        "up": int((dd > 0).sum()), "down": int((dd < 0).sum())})
                    r = out["rows"][-1]
                    print(f"{ds[:24]:24s} {who:24s} {cname:17s} n {r['n']:5d} {s_:10s} vs {b_:10s} {r['against_mrr']:.4f} -> {r['set_mrr']:.4f} "
                          f"{r['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] ({r['up']}/{r['down']})")
    (RESULTS / "combined_2_followup.json").write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("write-set")
    c = sub.add_parser("end-to-end")
    c.add_argument("datasets", nargs="+")
    c.add_argument("--processes", type=int, default=6)
    sub.add_parser("external")
    c = sub.add_parser("cells")
    c.add_argument("datasets", nargs="+")
    a = p.parse_args()
    {"write-set": write_set, "end-to-end": end_to_end, "external": external, "cells": cells}[a.command](a)


if __name__ == "__main__":
    main()
