"""pc-noorder: per-group movement of the quick-screen ablation (--drop s4_rank order_score) against the base arm.

Reads the candidate's paired evaluation (build/quickscreen/noorder/evaluation/result.json: class2_A and class2_B per
molecule, base arm vs candidate) and the public-comparison groups (results/public_compare/per_molecule.csv), and
writes results/pc/noorder/movement.json: per comparison group (theirs 1st only = 52, ours 1st only = 123, both,
neither) and per peak-count band, n, mean reciprocal rank in each arm, the paired delta with a 2,000-resample
molecule bootstrap (seed 0), better / worse counts and first-place counts. Also copies the fit's gain shares.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIT = ROOT / "build/quickscreen/noorder"
OUT = ROOT / "results/pc/noorder/movement.json"


def boot(d: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    if len(d) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def summary(df: pd.DataFrame) -> dict:
    d = (df.candidate_rr - df.baseline_rr).to_numpy()
    return {
        "n": int(len(df)),
        "base_mrr": round(float(df.baseline_rr.mean()), 4),
        "candidate_mrr": round(float(df.candidate_rr.mean()), 4),
        "delta": round(float(d.mean()), 4) if len(d) else None,
        "ci95": boot(d),
        "better": int((d > 0).sum()),
        "worse": int((d < 0).sum()),
        "base_first": int((df.baseline_rank == 1).sum()),
        "candidate_first": int((df.candidate_rank == 1).sum()),
    }


def main() -> None:
    res = json.loads((FIT / "evaluation/result.json").read_text())
    rows = []
    for g in ("class2_A", "class2_B"):
        for r in res["per_molecule"][g]:
            rows.append({**r, "eval_group": g})
    pm = pd.DataFrame(rows)
    pc = pd.read_csv(ROOT / "results/public_compare/per_molecule.csv")
    df = pm.merge(pc[["molecule_id", "group", "refs", "npeaks"]], on="molecule_id", how="inner", validate="1:1")
    assert len(df) == len(pc) == 609, (len(df), len(pc))
    out = {"what": __doc__.splitlines()[0], "fit": str(FIT.relative_to(ROOT)),
           "note": "ranks are the quick-screen base arm's (not P's) against the candidate's; class 2 A and B only",
           "all_609": summary(df), "by_public_group": {}, "by_refs0": {}, "by_npeaks": {}}
    for g, sub in df.groupby("group"):
        out["by_public_group"][g] = summary(sub)
    for g, sub in df[df.refs.astype(str) == "0"].groupby("group"):
        out["by_refs0"][g] = summary(sub)
    band = np.where(df.npeaks < 25, "<25 peaks", ">=25 peaks")
    for b, sub in df.groupby(band):
        out["by_npeaks"][b] = summary(sub)
    fit = json.loads((FIT / "fit.json").read_text())
    base = json.loads((Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/dean/mass-spec/build/quickscreen/base/fit.json")).read_text())
    out["gain_share"] = {"candidate": fit["gain_share"], "base": base["gain_share"]}
    cols = sorted(set(fit["gain_share"]) | set(base["gain_share"]))
    shift = {c: round(fit["gain_share"].get(c, 0.0) - base["gain_share"].get(c, 0.0), 4) for c in cols}
    out["gain_share_shift"] = dict(sorted(shift.items(), key=lambda kv: -abs(kv[1])))
    fams = {"documentation": ("pop", "pop_pmid", "pop_patent", "n_taxa"), "ranker": ("ranker_",), "analogue": ("analogue_",),
            "glacier": ("glacier_",), "frag": ("frag",), "poolstruct": ("poolstruct_",), "lib": ("lib_",),
            "order": ("s4_rank", "order_score")}
    def fam(c):
        for f, pre in fams.items():
            if c in pre or any(c.startswith(x) for x in pre if x.endswith("_") or x == "frag"):
                return f
        return "other"
    out["gain_share_by_family"] = {arm: {f: round(sum(v for c, v in g.items() if fam(c) == f), 4) for f in list(fams) + ["other"]}
                                   for arm, g in (("base", base["gain_share"]), ("candidate", fit["gain_share"]))}
    out["gain_share_note"] = "fit.json lists only columns with a share of at least about 0.004; the rest are absent (0 here)"
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "gain_share"}, indent=1))


if __name__ == "__main__":
    main()
