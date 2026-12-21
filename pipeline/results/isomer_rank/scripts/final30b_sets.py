"""The two sets of weights of the board check of final30B (20 November 2026, on the user's request): the default set
with the checkpoint final30B in the place of final30, and nothing else changed. No number is typed: every entry is
copied from the set it stands beside, and the checkpoint's SHA-256 is read from its install record.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/final30b_sets.py [--ranker-dir DIR]

final30B is final30's recipe (measured spectra only, 30 epochs) with one change: half of the curriculum's hard
negatives are drawn from the rest of PubChem (legacy-pipeline/results/ranker/README.md, "final30B: tier-B hard
negatives", 1 November 2026). It was not adopted then: +0.017 [+0.009, +0.026] for the ranker alone against the +0.03
required. Nothing is fitted here: b and every other weight are the default set's, fitted with final30.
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
BASE, TOP = "ranker-mean-of-three", "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
NEW_BASE = "ranker-mean-of-three-final30b"
NEW_TOP = "ranker-mean-of-three-final30b-glacier-fragments-substructure-npshare-before-obtainable"
OLD, NEW = "final30.pt", "final30B.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ranker-dir", default=str(OUT / "isomer_rank" / "ranker"), help="where final30B.pt is installed (its record beside it)")
    a = ap.parse_args()
    sha = json.loads((Path(a.ranker_dir) / "final30B.record.json").read_text())["copy"]["sha256"]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    base = json.loads((SETS / f"{BASE}.json").read_text())
    i = base["ranker_files"].index(OLD)
    base["ranker_files"][i], base["ranker_sha256s"][i] = NEW, sha
    base["ranker_sha256"] = ensemble_sha256(base["ranker_sha256s"])
    why = {"written_by": "pipeline/results/isomer_rank/scripts/final30b_sets.py (no number typed)", "date": datetime.date.today().isoformat(), "git_commit": commit,
           "what": f"a board check on the user's request of 20 November 2026: {OLD} replaced by {NEW} (SHA-256 {sha}); nothing fitted, nothing read locally",
           "final30B": "final30's recipe with half of the curriculum's hard negatives drawn from the rest of PubChem (legacy-pipeline/results/ranker/README.md)",
           "decision": "a candidate for one submission, not the default"}
    base["provenance"] = {**why, "of": f"{BASE}, entry for entry (its own provenance holds how b was fitted, with final30)"}
    (SETS / f"{NEW_BASE}.json").write_text(json.dumps(base, indent=1) + "\n")
    top = json.loads((SETS / f"{TOP}.json").read_text())
    top["extends"] = NEW_BASE
    top["fitted_on"] = {**top["fitted_on"], "ranker_sha256": base["ranker_sha256"]}
    top["provenance"] = {**why, "of": f"{TOP}, entry for entry (its own provenance holds how its weights were fitted, with final30 in the mean)"}
    (SETS / f"{NEW_TOP}.json").write_text(json.dumps(top, indent=1) + "\n")
    print(f"wrote {NEW_BASE}.json and {NEW_TOP}.json; the three checkpoints' digest {base['ranker_sha256']}")


if __name__ == "__main__":
    main()
