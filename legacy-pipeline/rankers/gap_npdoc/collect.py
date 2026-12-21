"""gap-npdoc: collect the record into results/gap/npdoc/ (run once, after build.py, the three fits and the two reads).

Copies each arm's fit.json, screen_all.json and screen_all.md (build/quickscreen/{coco_ng,sid_ng}), the GLACIER-free
base's fit.json and the manager's random-column control at the same rounds
(MASS_SPEC_INPUT_ROOT/build/quickscreen/null_random_r720), and writes record.json: per arm the groups, the per-slice
paired differences and the contrast between the natural-product and the gnps slice.

The contrast. Per group and arm, mean(candidate - base reciprocal rank) over the np molecules minus the same mean over
the gnps molecules, from the read's own per-molecule reciprocal ranks (evaluation_all/result.json); its 95 % interval
resamples each slice's molecules independently (rankers.quickscreen.boot_mean: 2,000 resamples, seed 0). A molecule's
slice is the suite's metadata field `slice`, read for the read's molecules only (a parquet filter on their ids).

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/gap_npdoc/collect.py --started 2026-11-06T15:37:38Z
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.quickscreen import GROUPS, boot_mean  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
RESULTS = ROOT / "results/gap/npdoc"
QS = ROOT / "build/quickscreen"
BASE, ARMS = "base_ng", ("coco_ng", "sid_ng")
CONTROL = INPUT / "build/quickscreen/null_random_r720"
SLICES = ("np", "gnps", "tb")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(src: Path, name: str) -> dict:
    dst = RESULTS / name
    if dst.exists():
        raise SystemExit(f"{dst} exists: completed evidence is never overwritten")
    shutil.copyfile(src, dst)
    return {"file": name, "from": str(src), "sha256": sha256(dst)}


def per_slice(result: dict, screen: dict, slice_of: dict) -> tuple[dict, dict]:
    """Per group and slice the paired difference recomputed from the per-molecule reciprocal ranks (checked against the
    screen's own slice rows), and per group the np - gnps contrast."""
    rows, contrast = {}, {}
    for g in GROUPS:
        pm = pd.DataFrame(result["per_molecule"][g])
        d = (pm["candidate_rr"] - pm["baseline_rr"]).to_numpy(np.float64)
        s = np.array([slice_of[m] for m in pm["molecule_id"].astype(str)])
        part = {}
        for v in SLICES:
            x = d[s == v]
            part[v] = x
            if not len(x):
                rows[f"{g}_{v}"] = {"n": 0}
                continue
            mine = {"n": int(len(x)), "base_mrr": round(float(pm["baseline_rr"].to_numpy()[s == v].mean()), 4),
                    "candidate_mrr": round(float(pm["candidate_rr"].to_numpy()[s == v].mean()), 4),
                    "delta": round(float(x.mean()), 4), "ci95": screen["slices"][f"{g}_{v}"]["ci95"],
                    "ci95_from": "the screen (labtools.evaluate's paired bootstrap)",
                    "better": int((x > 0).sum()), "worse": int((x < 0).sum())}
            theirs = screen["slices"][f"{g}_{v}"]
            if theirs["n"] != mine["n"] or abs(theirs["delta"] - mine["delta"]) > 1e-4:
                raise SystemExit(f"{g}_{v}: the screen's slice row {theirs} differs from the per-molecule recomputation {mine}")
            rows[f"{g}_{v}"] = mine
        if len(d) != sum(len(x) for x in part.values()):
            raise SystemExit(f"{g}: molecules outside the slices {SLICES}")
        if len(part["np"]) and len(part["gnps"]):
            contrast[g] = {"np_minus_gnps": round(float(part["np"].mean() - part["gnps"].mean()), 4),
                           "ci95": boot_mean([(part["np"], 1.0), (part["gnps"], -1.0)]),
                           "n_np": int(len(part["np"])), "n_gnps": int(len(part["gnps"]))}
        else:
            contrast[g] = None  # the group holds no natural-product molecule
    return rows, contrast


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--started", required=True, help="the experiment's start (UTC, ISO)")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    files = [copy(QS / BASE / "fit.json", f"{BASE}_fit.json")]
    for arm in ARMS:
        files += [copy(QS / arm / n, f"{arm}_{n}") for n in ("fit.json", "screen_all.json", "screen_all.md")]
    files += [copy(CONTROL / n, "null_random_r720_" + n) for n in ("fit.json", "screen.json", "screen.md")]
    files.append({"file": "blocks.json", "sha256": sha256(RESULTS / "blocks.json")})
    blocks = json.loads((RESULTS / "blocks.json").read_text())
    null = json.loads((RESULTS / "null_random_r720_screen.json").read_text())
    base_fit = json.loads((RESULTS / f"{BASE}_fit.json").read_text())
    arms, slice_of = {}, None
    for arm in ARMS:
        fit = json.loads((RESULTS / f"{arm}_fit.json").read_text())
        screen = json.loads((RESULTS / f"{arm}_screen_all.json").read_text())
        result = json.loads((QS / arm / "evaluation_all/result.json").read_text())
        if slice_of is None:
            mols = sorted({str(r["molecule_id"]) for g in GROUPS for r in result["per_molecule"][g]})
            meta = pd.read_parquet(INPUT / result["suite"]["metadata"], columns=["molecule_id", "slice"],
                                   filters=[("molecule_id", "in", mols)])
            slice_of = dict(zip(meta["molecule_id"].astype(str), meta["slice"].astype(str)))
        rows, contrast = per_slice(result, screen, slice_of)
        arms[arm] = {"fit": {k: fit[k] for k in ("rounds", "rounds_fixed", "threads", "seed", "dropped", "new_columns",
                                                 "gain_share_new", "gain_share_each_new", "training_molecules")},
                     "n_features": len(fit["features"]), "groups": screen["groups"], "test_like": screen["test_like"],
                     "expected_board": screen["expected_board"], "slices": rows, "np_minus_gnps": contrast,
                     "evaluation_manifest_sha256": result.get("manifest_sha256"),
                     "molecules_read": len(result["selection"]["molecule_ids"])}
    doc = {
        "what": "gap-npdoc: the COCONUT columns and the substance-count columns read per query slice with GLACIER-free arms "
                "over every tier-1 dev molecule (final slice excluded)",
        "question": "Read over all dev molecules with GLACIER-free arms, do the COCONUT columns and the substance-count columns "
                    "help on the Enveda natural-product slice while they do not on the gnps slice?",
        "design": {"fits": "rankers/quickscreen.py fit --rounds 720 --threads 8 --drop (the seven glacier_* columns): base_ng "
                           "(no blocks), coco_ng (ten COCONUT columns), sid_ng (nine substance-count columns); tier-2 blocks: "
                           "the two experiments' own (sha256 in each arm's fit.json)",
                   "reads": "rankers/quickscreen.py read --base base_ng --keep-ids build/gap_npdoc/dev_all_nofinal.txt --tag all "
                            "with the tier-1 blocks rebuilt by rankers/gap_npdoc/build.py (blocks.json)",
                   "bootstrap": "over molecules, 2,000 resamples, seed 0"},
        "decisions": [
            "The reads' --keep-ids is build/quickscreen/dev_all.txt minus the final slice's ids, not dev_all.txt itself: "
            "dev_all.txt names the final slice's 488 molecules, the read's table join wants a block row for every row of the "
            "kept molecules, and building those rows would load final-slice molecules (their is_answer included, for the "
            "donor rule). The suite removes the final slice either way, so the molecules scored are the same.",
            "The tier-1 blocks were rebuilt for every kept molecule with the two builders' functions; on the GLACIER-clean "
            "molecules they are bit-identical to the experiments' own blocks (blocks.json).",
            "No random-column arm was fitted without GLACIER's columns: the noise quoted is the manager's control with "
            "GLACIER's columns on the GLACIER-clean molecules (null_random_r720_*), as the brief says."],
        "kept_ids": blocks["kept_ids"],
        "base_fit": {k: base_fit[k] for k in ("rounds", "rounds_fixed", "threads", "seed", "dropped", "training_molecules")}
                    | {"n_features": len(base_fit["features"])},
        "arms": arms,
        "random_column_control": {"what": "the manager's control: one random column at 720 rounds, with GLACIER's columns, read "
                                          "on the GLACIER-clean dev molecules (not this experiment's arms or molecules)",
                                  "groups": null["groups"], "test_like": null["test_like"]},
        "files": files, "started": a.started, "collected": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = RESULTS / "record.json"
    if out.exists():
        raise SystemExit(f"{out} exists: completed evidence is never overwritten")
    out.write_text(json.dumps(doc, indent=1) + "\n")
    for arm in ARMS:
        print(arm, "gain share", arms[arm]["fit"]["gain_share_new"])
        for g in ("class1_refs", "class2_A"):
            for v in SLICES:
                r = arms[arm]["slices"][f"{g}_{v}"]
                if r["n"]:
                    print(f"  {g}_{v}: n {r['n']} base {r['base_mrr']:.4f} delta {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
                          f"better/worse {r['better']}/{r['worse']}")
            c = arms[arm]["np_minus_gnps"][g]
            print(f"  {g}: np - gnps {c['np_minus_gnps']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]")
        print("  groups without np molecules:", [g for g, c in arms[arm]["np_minus_gnps"].items() if c is None])


if __name__ == "__main__":
    main()
