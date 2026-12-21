"""Write the two sets of weights for the Track 2 timsTOF-simulated ranker (`sim67_timstof.pt`):
the shipped 0.425 default (`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`)
with `sim67_timstof.pt` in place of `sim50.pt` in the mean of three checkpoints (`sim67.pt`, `sim67_timstof.pt`,
`final30B.pt`). No number is typed: every weight and option is copied entry-for-entry from the shipped sets, and the
checkpoint's SHA-256 is read from its install record (`sim67_timstof.record.json`).

  .venv/bin/python -I pipeline/results/timstof_downstream/scripts/sim67_timstof_sets.py [--ranker-dir DIR]

`sim67_timstof.pt` is `sim67`'s exact contrastive recipe (`legacy-pipeline/results/ranker/README.md`, 67% simulated
molecules per epoch, 30 epochs, 43,920 steps, same held-out split) trained with timsTOF `[M+H]+` 35 eV simulated
spectra from the Stage 2 `s2_arm3` GLACIER simulator (`pipeline/results/timstof_downstream/track2_ranker.md`).
Nothing is refitted: b and every other weight are held at the shipped 0.425 default's values.
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from pipeline.isomer_rank.scorers import ensemble_sha256  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

SETS = ROOT / "pipeline" / "isomer_rank" / "weight_sets"
BASE = "ranker-mean-of-three-final30b"
TOP = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
NEW_BASE = "ranker-mean-of-three-sim67timstof-final30b"
NEW_TOP = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
OLD, NEW = "sim50.pt", "sim67_timstof.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--ranker-dir",
        default=str(OUT / "isomer_rank" / "ranker"),
        help="directory where sim67_timstof.pt and sim67_timstof.record.json are installed",
    )
    a = ap.parse_args()
    record_path = Path(a.ranker_dir) / "sim67_timstof.record.json"
    sha = json.loads(record_path.read_text())["copy"]["sha256"]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    base = json.loads((SETS / f"{BASE}.json").read_text())
    i = base["ranker_files"].index(OLD)
    base["ranker_files"][i], base["ranker_sha256s"][i] = NEW, sha
    base["ranker_sha256"] = ensemble_sha256(base["ranker_sha256s"])
    why = {
        "written_by": "pipeline/results/timstof_downstream/scripts/sim67_timstof_sets.py (no number typed)",
        "date": datetime.date.today().isoformat(),
        "git_commit": commit,
        "what": (
            f"Track 2 timsTOF-simulated ranker ({NEW}, SHA-256 {sha}) in place of {OLD} in the mean of three "
            f"checkpoints (sim67.pt, {NEW}, final30B.pt); nothing refitted"
        ),
        "sim67_timstof": (
            "sim67's exact contrastive recipe (67% simulated molecules per epoch, 30 epochs, 43,920 steps) trained "
            "with timsTOF [M+H]+ 35 eV spectra simulated by Stage 2 s2_arm3 (pipeline/results/timstof_downstream/track2_ranker.md)"
        ),
        "evaluation": (
            "folds 0-4 unseen pooled +0.0045 [+0.0004, +0.0086] (3,402 mols, nolib); CASMI 2022 transfer key 172 row "
            "+0.0054 nolib / +0.0055 noref (#1: 54->57); CASMI 2017 +0.0276 [+0.0070, +0.0503] (+0.0543 unseen)"
        ),
        "decision": "candidate for Kaggle submission, not the default until board score is reviewed",
    }
    base["provenance"] = {**why, "of": f"{BASE}, entry for entry (its own provenance holds how b was fitted)"}
    (SETS / f"{NEW_BASE}.json").write_text(json.dumps(base, indent=1) + "\n")

    top = json.loads((SETS / f"{TOP}.json").read_text())
    top["extends"] = NEW_BASE
    top["fitted_on"] = {**top["fitted_on"], "ranker_sha256": base["ranker_sha256"]}
    top["provenance"] = {**why, "of": f"{TOP}, entry for entry (its own provenance holds the shipped 0.425 weights)"}
    (SETS / f"{NEW_TOP}.json").write_text(json.dumps(top, indent=1) + "\n")
    print(f"wrote {NEW_BASE}.json and {NEW_TOP}.json; ensemble digest {base['ranker_sha256']}")


if __name__ == "__main__":
    main()
