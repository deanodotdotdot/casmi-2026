"""The set of weights of the board check of the water rule (20 November 2026, on the user's request): the default set
with the fragment term's water rule on, and nothing else changed. Every entry is copied from the default set; the one
new entry is `fragment_water`, the number of waters a fragment may lose (2, the value read in the study).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_water_set.py

The water rule (pipeline/isomer_rank/fragments.py, ion_table): for the proton carrier, a bond-cut fragment that holds n
or more oxygen atoms also gives the ions of the fragment less n waters. Read on the development folds only, on the
never-seen C, H, O molecules with the answer at places 2 to 25 (study-isomer-chemistry, scripts/water_fragments.py):
the answer's fragments explain a median 40 % of a steroid's spectrum against 6 %, and the answer is explained better
than a candidate ahead of it in 0.58 of the pairs against 0.49. The weights f and l are NOT fitted again around the
rule, and no reading of the evaluation datasets was made: the user asked for a smoke run and the board.
"""
from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SETS = ROOT / "pipeline" / "isomer_rank" / "weight_sets"
OLD = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
NEW = "ranker-mean-of-three-glacier-fragments-water-substructure-npshare-before-obtainable"
WATERS = 2


def main() -> None:
    s = json.loads((SETS / f"{OLD}.json").read_text())
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    s["fragment_water"] = WATERS
    s["provenance"] = {"written_by": "pipeline/results/isomer_rank/scripts/fragment_water_set.py", "date": datetime.date.today().isoformat(), "git_commit": commit,
                       "of": f"{OLD}, entry for entry (its own provenance holds how its weights were fitted)",
                       "fragment_water": f"{WATERS}: the fragment term's water rule (fragments.ion_table); f and l are the base set's, not fitted again around the rule",
                       "what": "a board check on the user's request of 20 November 2026, after a smoke run only; no reading of the evaluation datasets",
                       "decision": "a candidate for one submission, not the default"}
    (SETS / f"{NEW}.json").write_text(json.dumps(s, indent=1) + "\n")
    print(f"wrote {NEW}.json")


if __name__ == "__main__":
    main()
