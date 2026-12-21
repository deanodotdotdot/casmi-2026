"""Experiment 2's post-hoc analyses (not pre-registered; written after calibration.json was read, and labelled so in
results/evaluation/class3-radius/exp2/README.md). calibration.json stays the pre-registered record.

  1. group bounds      the would-be-A-only, would-be-B-only and would-be-3-only calibrations with each group's own bin
                       merge (the pre-registered variant used the headline's merge, which leaves would-be 3 without a
                       molecule in [0, 0.3) and so returned NaN)
  2. composition       what the reference panels are made of: acyclic share, the share whose nearest library structure
                       has an identical fingerprint (chain-length homologues: Morgan radius 2 saturates on long alkyl
                       chains), the share whose nearest library structure comes from the same library source
  3. restricted refs   the headline calibration with the references restricted to cyclic molecules, and to cyclic
                       molecules without an identical-fingerprint neighbour; their board at p3 0.3 and their power

  4. board table       the board at p2B 0.2 for each p3 with the class-3 term set to experiment 1's readings and to the
                       calibrations above (board_by_reading.json; the costs as calibration.json records them)

  .venv/bin/python -I benchmark/class3_radius/posthoc.py [--board-table]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_radius import RESULTS, inp  # noqa: E402

OUT = RESULTS / "exp2"


def board_table() -> None:
    """board_by_reading.json: 0.19 d1 + 0.28 d2A + 0.2 d(regrouped) + p3 d3 for named class-3 terms."""
    from benchmark.class3_radius.calibrate import P1, P2A, P3
    pre = json.loads((OUT / "calibration.json").read_text())
    post = json.loads((OUT / "calibration_posthoc.json").read_text())
    r1 = json.loads((RESULTS / "exp1" / "readings.json").read_text())["summary"]
    c = pre["costs_from_read_c3"]
    fixed = P1 * c["class1"] + P2A * c["would-be A"] + 0.2 * c["regrouped mean"]
    terms = {f"exp1 dev {k}": r1["all"][k]["mrr"] for k in ("exact", "r0.9", "r0.8", "r0.7", "r0.6", "r0.5", "scaffold")}
    terms["exp1 would-be 3 exact"] = r1["would-be 3"]["exact"]["mrr"]
    for r in ("R1", "R2"):
        terms[f"{r} calibrated (pre-registered)"] = pre["calibration"][r]["headline"]["mrr"]
        for g in ("would-be A", "would-be 3"):
            terms[f"{r} {g}-only bound"] = post["group_bounds"][r][g]["mrr"]
        x = post["restricted"][r]["cyclic, no identical-fingerprint neighbour"]
        terms[f"{r} cyclic, no identical-fp"] = x["calibration"]["mrr"]
        terms[f"{r} cyclic, no identical-fp, would-be 3-only bound"] = x["group_bounds"]["would-be 3"]["mrr"]
    doc = {"formula": "0.19 d(class 1) + 0.28 d(would-be A) + 0.2 d(regrouped, mean) + p3 d(class 3); costs from read_c3.json",
           "costs": c, "fixed_part_at_p2B_0.2": round(fixed, 5),
           "board": {k: {"class3": v, **{f"p3={p:g}": round(fixed + p * v, 4) for p in P3}} for k, v in terms.items()}}
    (OUT / "board_by_reading.json").write_text(json.dumps(doc, indent=1) + "\n")


def main() -> None:
    if "--board-table" in sys.argv:
        board_table()
        return
    import pyarrow.parquet as pq
    from benchmark.class3_radius.calibrate import Strata, board, calibrated, cell_table, observations, power
    from benchmark.class3_radius.novelty import distribution
    from rankers.common import git_commit, log
    from rankers.realistic import group_masks
    pre = json.loads((OUT / "calibration.json").read_text())
    costs = pre["costs_from_read_c3"]
    obs = observations()
    ids = np.array(sorted(obs["molecule_id"].unique()))
    cells = cell_table(obs)
    st = Strata(cells, ids)
    gm = group_masks(ids)
    refs = {n: pd.read_parquet(OUT / f"novelty_{n}_dev.parquet") for n in ("R1", "R2")}
    lib_src = pq.read_table(inp("build/clean/combined.parquet"), columns=["molecule_key", "ingest_lib"]).to_pandas()
    src = lib_src.groupby("molecule_key")["ingest_lib"].agg(lambda s: s.value_counts().index[0])
    doc = {"git_commit": git_commit(), "note": "post hoc: not pre-registered; calibration.json is the pre-registered record",
           "group_bounds": {}, "composition": {}, "restricted": {}}
    for name, nv in refs.items():
        ref_nn = nv["nn_lib"].to_numpy(np.float64)
        doc["group_bounds"][name] = {}
        for g in ("would-be A", "would-be B", "would-be 3"):
            keep = set(ids[gm[g]])
            sub = cells[cells["molecule_id"].isin(keep)]
            c = calibrated(Strata(sub, np.array(sorted(keep))), ref_nn)
            c.pop("boot")
            doc["group_bounds"][name][g] = c
        s = nv["molecule_key"].map(src)
        doc["composition"][name] = {"n": int(len(nv)), "acyclic": round(float((nv["scaffold_seen"] == "acyclic").mean()), 4),
                                    "identical_fp_neighbour": round(float((nv["nn_lib"] >= 0.99995).mean()), 4),
                                    "nearest_from_same_source": round(float((s == nv["nn_lib_key"].map(src)).mean()), 4),
                                    "sources": s.value_counts().head(6).to_dict()}
        doc["restricted"][name] = {}
        for lab, mask in (("cyclic", nv["scaffold_seen"] != "acyclic"),
                          ("cyclic, no identical-fingerprint neighbour", (nv["scaffold_seen"] != "acyclic") & (nv["nn_lib"] < 0.99995))):
            sub = nv[mask]
            c = calibrated(st, sub["nn_lib"].to_numpy(np.float64))
            b = c.pop("boot")
            doc["restricted"][name][lab] = {"n": int(len(sub)), "nn_lib": distribution(sub["nn_lib"]), "calibration": c,
                                            "board_p2B_0.2": {k: v for k, v in board(c["mrr"], b, costs).items() if k.endswith("p2B=0.2")},
                                            "power": power(c["sd_per_molecule"])}
            gb = {}
            for g in ("would-be A", "would-be 3"):
                keep = set(ids[gm[g]])
                cg = calibrated(Strata(cells[cells["molecule_id"].isin(keep)], np.array(sorted(keep))), sub["nn_lib"].to_numpy(np.float64))
                cg.pop("boot")
                gb[g] = {"mrr": cg["mrr"], "ci95": cg["ci95"]}
            doc["restricted"][name][lab]["group_bounds"] = gb
    t1 = pd.read_parquet(RESULTS / "exp1" / "novelty_per_molecule.parquet")
    t1 = t1[t1["condition"] == "exact"]
    doc["composition"]["tier-1 dev (exact)"] = {"n": int(len(t1)), "acyclic": round(float((t1["scaffold_seen"] == "acyclic").mean()), 4),
                                                "identical_fp_neighbour": round(float((t1["nn_lib"] >= 0.99995).mean()), 4)}
    out = OUT / "calibration_posthoc.json"
    if out.exists():
        raise SystemExit(f"completed evidence already exists: {out}")
    out.write_text(json.dumps(doc, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
