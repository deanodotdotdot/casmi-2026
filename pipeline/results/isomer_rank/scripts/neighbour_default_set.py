"""The set of weights of the board check of the neighbour term on the default set (21 November 2026, on the user's
request): the default set with the batch-analogue term (pipeline/isomer_rank/batch_term.py) on, and nothing else
changed. No number is typed: every entry is copied from the default set, and the term's three entries (ba, batch_eps,
batch_rule) from the set its own experiment wrote, ranker-glacier-fragments-analogues-batch.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/neighbour_default_set.py

The term lets the molecules of one run inform each other: when two queries' spectra match under a mass shift, each
candidate of one gains credit for its structural likeness to the other's first candidate (batch_analogues.md). Its
weight ba = 2.0404 was fitted on 17 November 2026 around the default set of that day, ranker-glacier-fragments-analogues,
every other weight held. It is NOT fitted again here. Known before this check (combined.md, round 3): fitted again
together with f, l and an around the sets of 17 November's combination, ba came out negative (-0.59 on the set this one
extends, less npobt) and the development gain was +0.001. The user asked for the board's reading of the term on the
default set; a fit on the development folds lost on the board on 18 November 2026, so the weight is held.
"""
from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SETS = ROOT / "pipeline" / "isomer_rank" / "weight_sets"
OLD = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
TERM = "ranker-glacier-fragments-analogues-batch"
NEW = "ranker-mean-of-three-glacier-fragments-substructure-batch-npshare-before-obtainable"
ENTRIES = ("ba", "batch_eps", "batch_rule")


def main() -> None:
    s = json.loads((SETS / f"{OLD}.json").read_text())
    t = json.loads((SETS / f"{TERM}.json").read_text())
    clash = [k for k in ENTRIES if k in s]
    if clash:
        raise SystemExit(f"{OLD} already holds {clash}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for k in ENTRIES:
        s[k] = t[k]
    s["provenance"] = {"written_by": "pipeline/results/isomer_rank/scripts/neighbour_default_set.py", "date": datetime.date.today().isoformat(), "git_commit": commit,
                       "of": f"{OLD}, entry for entry (its own provenance holds how its weights were fitted)",
                       "batch": f"{', '.join(ENTRIES)} copied from {TERM} (fitted by batch_analogues.py around ranker-glacier-fragments-analogues, every other weight "
                                "held); not fitted again around this set",
                       "known": "combined.md, round 3: refitted with f, l and an around the sets of 17 November's combination, ba was negative and the development gain +0.001",
                       "what": "a board check on the user's request of 21 November 2026, after a smoke run; no reading of the evaluation datasets before the upload",
                       "decision": "a candidate for one submission, not the default"}
    (SETS / f"{NEW}.json").write_text(json.dumps(s, indent=1) + "\n")
    print(f"wrote {NEW}.json: ba {s['ba']}, batch_eps {s['batch_eps']}")


if __name__ == "__main__":
    main()
