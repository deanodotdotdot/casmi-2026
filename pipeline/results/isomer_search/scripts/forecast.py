"""The forecast written before the enumerate-and-score submission (the repository's practice: "Predicted before the
submission"): what the pilot's G and H at the submission's setting (depth 1) imply for the public board, over the
archive's range for the share p of answers in no database (0.1 to 0.37).

  /home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/forecast.py \
      --pilot pipeline/results/isomer_search/pilot.json --record pipeline/results/isomer_search/forecast.json

The expected change of a molecule's reciprocal rank is p G - (1 - p) H (pipeline/docs/enumerate-and-score.md, section
10.3), from the pilot's resamples (pilot_read.share_change). The base is the board score of the pipeline the stage is
added to, `ranker-glacier`, 0.392 (main's pipeline/deploy/SUBMISSIONS.md); the forecast is that score plus the expected
change, read on the pilot's whole panel, on its molecules unseen by all three models and on its molecules MIST never saw.
Nothing here is fitted.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

BASE_BOARD = 0.392  # ranker-glacier's public score (main's pipeline/deploy/SUBMISSIONS.md, 13 November 2026)
SETTING = "d1"  # the submission's (the design's registration of 16 November 2026)
POINT_SHARE = "0.2"  # the stated forecast's share of answers in no database: inside the archive's range 0.1 to 0.37
NOISE = 0.03  # board differences under this are noise (the archive's rule, AGENTS.md)
STATED_RULE = ("the forecast is the base plus the whole panel's expected change at p = 0.2; its range runs from the lowest to the highest "
               "end of the 95% intervals over every population and share read (the whole panel, the molecules unseen by all three "
               "models, the molecules MIST never saw; p = 0.1 to 0.37); a board score within 0.03 of the base is not evidence either way")


def forecast(pilot: dict) -> dict:
    s = pilot["settings"][SETTING]
    out = {"what": " ".join(__doc__.split("\n\n")[0].split()), "base_board": BASE_BOARD, "setting": SETTING, "written": time.strftime("%Y-%m-%d %H:%M"),
           "populations": {}}
    for pop in ("all", "unseen", "unseen_by_mist"):
        ch = s["expected_change"].get(pop)
        d = s["decision"].get(pop)
        if ch is None or d is None:
            continue
        rows = {p: {"change": v["value"], "change_interval": v["interval"], "board": BASE_BOARD + v["value"],
                    "board_interval": [BASE_BOARD + v["interval"][0], BASE_BOARD + v["interval"][1]]} for p, v in ch.items()}
        out["populations"][pop] = {"molecules": d["molecules"], "G": d["estimates"]["G"], "H": d["estimates"]["H"], "p0": d["estimates"]["p0"],
                                   "pB": d["estimates"]["pB"], "by_share": rows}
    lows = [r["board_interval"][0] for v in out["populations"].values() for r in v["by_share"].values()]
    highs = [r["board_interval"][1] for v in out["populations"].values() for r in v["by_share"].values()]
    out["stated"] = {"rule": STATED_RULE, "forecast": round(out["populations"]["all"]["by_share"][POINT_SHARE]["board"], 3),
                     "low": round(min(lows), 3), "high": round(max(highs), 3), "noise": NOISE,
                     "not_evidence": [round(BASE_BOARD - NOISE, 3), round(BASE_BOARD + NOISE, 3)]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--record", required=True)
    a = ap.parse_args()
    f = forecast(json.loads(Path(a.pilot).read_text()))
    Path(a.record).write_text(json.dumps(f, indent=1) + "\n")
    for pop, v in f["populations"].items():
        print(pop, v["molecules"], {p: round(r["board"], 3) for p, r in v["by_share"].items()})
    print("stated", f["stated"])


if __name__ == "__main__":
    main()
