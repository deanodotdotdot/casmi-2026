"""The organism prior's test (pipeline/docs/ranking-evidence-model.md, section 10, written and committed before the run).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/organism_prior_test.py weights [--weights W]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/evaluation_refit.py run --variants organisms_ana --datasets <all six> ...
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/evaluation_refit.py report --variants organisms_ana --base joint_ana \
      --external organisms_ana --name organism_prior ...
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/organism_prior_test.py verdict

weights  writes the variant `organisms_ana`'s per-molecule weights, W/organisms_ana/<dataset>.parquet: the flat tier 3's
         (W/joint_ana, fitted without each development molecule's fold) with the organism exponent 1 (`organism`).
verdict  applies the rule to evaluation_refit.py's record of the readings (pipeline/results/isomer_rank/organism_prior.json):
         the organism prior is proposed when CASMI 2022 transfer's never-seen molecules with no reference left and an
         annotated answer gain, board-like, with the 95 % interval above zero; the board forecast is 0.386 + 0.57 x that
         gain, its range from the interval's ends. Writes pipeline/results/isomer_rank/organism_prior_test.json and .md.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import pandas as pd  # noqa: E402

from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.isomer_rank import DEV, RESULTS  # noqa: E402
from pipeline.isomer_rank.fit import DEV_DATASETS, EXTERNAL_DATASETS  # noqa: E402

EXPONENT = 1.0
BASE, VARIANT = "joint_ana", "organisms_ana"
BOARD_NOW, BOARD_FACTOR = 0.386, 0.57  # notebook version 12's public score; AGENTS.md's board guidance
KEY = ("casmi2022_transfer", "board_stratum_annotated")
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products", "gnps_timstof_stress": "GNPS timsTOF stress",
         "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017"}


def weights(a) -> None:
    for ds in DEV_DATASETS + EXTERNAL_DATASETS:
        w = pd.read_parquet(Path(a.weights) / BASE / f"{ds}.parquet")
        out = Path(a.weights) / VARIANT / f"{ds}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        w.assign(organism=EXPONENT).to_parquet(out, index=False)
        print(f"{out}: {len(w):,} molecules")


def verdict(a) -> None:
    rec = json.loads((RESULTS / "organism_prior.json").read_text())
    ext = rec["readings"]["external"]
    k = ext[KEY[0]][VARIANT][KEY[1]]["b_t1"]
    passes = k["difference"] > 0 and k["interval"][0] > 0
    lo, hi = k["interval"]
    out = {"what": "the organism prior's test (pipeline/docs/ranking-evidence-model.md, section 10)", "date": datetime.date.today().isoformat(),
           "git_commit": git_commit(), "exponent": EXPONENT, "base": BASE, "variant": VARIANT, "readings": "pipeline/results/isomer_rank/organism_prior.json",
           "rule": {"reading": "CASMI 2022 transfer, never seen, no reference left, reachable, annotated answer; board-like MRR@25, paired",
                    "molecules": k["n"], "before": k["base"], "after": k["new"], "difference": k["difference"], "interval": k["interval"],
                    "higher": k["higher"], "lower": k["lower"], "passes": bool(passes)},
           "board_forecast": {"central": round(BOARD_NOW + BOARD_FACTOR * k["difference"], 3),
                              "range": [round(BOARD_NOW + BOARD_FACTOR * lo, 3), round(BOARD_NOW + BOARD_FACTOR * hi, 3)],
                              "method": f"{BOARD_NOW} (notebook version 12) + {BOARD_FACTOR} x the gain on the rule's reading (AGENTS.md)"},
           "other_readings": {part: {ds: {s: v[VARIANT][s]["b_t1"] for s in v[VARIANT]} for ds, v in by.items()} for part, by in rec["readings"].items()}}
    (RESULTS / "organism_prior_test.json").write_text(json.dumps(out, indent=1) + "\n")
    f = lambda r: "–" if not r.get("n") else f"{r['base']:.3f} → {r['new']:.3f}, {r['difference']:+.3f} [{r['interval'][0]:+.3f}, {r['interval'][1]:+.3f}] ({r['higher']} up, {r['lower']} down)"  # noqa: E731
    strata = ["all", "never_seen", "board_stratum", "board_stratum_annotated", "never_seen_pubchem_only"]
    names = {"all": "every molecule", "never_seen": "never seen", "board_stratum": "never seen, no reference left", "board_stratum_annotated": "… annotated answer",
             "never_seen_pubchem_only": "never seen, PubChem-only answer"}
    L = ["# The organism prior's test", "",
         f"{out['date']}. Written by [`scripts/organism_prior_test.py`](scripts/organism_prior_test.py) from [`organism_prior.json`](organism_prior.json) "
         "(`evaluation_refit.py`, with the readings' page [organism_prior.md](organism_prior.md)). The change and the rule are section 10 of "
         "[the design note](../../docs/ranking-evidence-model.md), committed before the run: each source's share spread in proportion to (1 + organisms), "
         "everything else as the flat tier 3 (`joint_ana`).", "",
         f"**The rule's verdict: the organism prior {'passes' if passes else 'fails'}.** CASMI 2022 transfer's never-seen molecules with no reference left and an "
         f"annotated answer ({k['n']}), board-like MRR@25: {f(k)}.", ""]
    if passes:
        bf = out["board_forecast"]
        L += [f"**Board forecast, written before any submission: {bf['central']}, range {bf['range'][0]} to {bf['range'][1]}** ({bf['method']}).", ""]
    L += ["Board-like MRR@25, the flat tier 3 → with the organism prior, paired by molecule (95 % interval). The development datasets are read on folds 0 to 4; "
          "CASMI 2022 transfer and CASMI 2017 are the external check, read once.", "",
          "| dataset | " + " | ".join(names[s] for s in strata) + " |", "|---|" + "---|" * len(strata)]
    for part, by in out["other_readings"].items():
        for ds, v in by.items():
            L.append(f"| {NAMES[ds]}{' (external)' if part == 'external' else ''} | " + " | ".join(f(v.get(s, {})) for s in strata) + " |")
    (RESULTS / "organism_prior_test.md").write_text("\n".join(L) + "\n")
    print(json.dumps(out["rule"]), json.dumps(out["board_forecast"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("weights", "verdict"))
    ap.add_argument("--weights", default=str(DEV / "evaluation" / "weights"))
    a = ap.parse_args()
    {"weights": weights, "verdict": verdict}[a.action](a)


if __name__ == "__main__":
    main()
