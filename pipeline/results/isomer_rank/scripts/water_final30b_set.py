"""The set of weights of the board check of the water rule together with final30B (21 November 2026, on the user's
request): the default set with the checkpoint final30B in the place of final30 (final30b_sets.py; public board 0.421
alone) and the fragment term's water rule on (fragment_water_set.py; public board 0.424 alone). Every entry is copied
from those two sets; nothing is fitted and no number is typed. The set scored 0.425 on the public board (submission
58660446) and is the default set since the user's decision of 21 November 2026.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/water_final30b_set.py
"""
from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SETS = ROOT / "pipeline" / "isomer_rank" / "weight_sets"
FINAL30B = "ranker-mean-of-three-final30b-glacier-fragments-substructure-npshare-before-obtainable"
WATER = "ranker-mean-of-three-glacier-fragments-water-substructure-npshare-before-obtainable"
NEW = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"


def main() -> None:
    s = json.loads((SETS / f"{FINAL30B}.json").read_text())
    water = json.loads((SETS / f"{WATER}.json").read_text())
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    s["fragment_water"] = water["fragment_water"]
    s["provenance"] = {"written_by": "pipeline/results/isomer_rank/scripts/water_final30b_set.py (no number typed)", "date": datetime.date.today().isoformat(),
                       "git_commit": commit, "of": f"{FINAL30B}, entry for entry, with fragment_water of {WATER}",
                       "what": "a board check on the user's request of 21 November 2026, after a smoke run only: the two changes that scored 0.421 and 0.424 "
                               "alone (the default set 0.420), together; nothing fitted, no reading of the evaluation datasets",
                       "decision": "submitted on 21 November 2026 (submission 58660446): public score 0.425 (the default set of 18 November 2026 "
                                   "0.420; final30B alone 0.421; the water rule alone 0.424; differences under 0.03 are noise). The default set (DEFAULT) "
                                   "since the user's decision of 21 November 2026 (fit.py --refit-set --default)"}
    (SETS / f"{NEW}.json").write_text(json.dumps(s, indent=1) + "\n")
    print(f"wrote {NEW}.json: extends {s['extends']}, fragment_water {s['fragment_water']}")


if __name__ == "__main__":
    main()
