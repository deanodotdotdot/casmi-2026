"""Post-hoc description (no decision rests on it): the fallback's fitted effective energies against the physical table.

Over the classes with at least fitted.MIN_ANSWER_CUTS answer cuts in every fold's training molecules, the Spearman
correlation between the physical D298 (predict/scorers/fragbde_params.json) and the mean over folds of the fitted
effective energy (results/rankers/fragbde/fitted_energies.json), and both orders.

  /home/dean/mass-spec/.venv/bin/python -I rankers/fragbde/compare_energies.py --out results/rankers/fragbde/energies_compared.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fitted", default=str(ROOT / "results/rankers/fragbde/fitted_energies.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from scipy.stats import spearmanr
    from rankers.common import dump, git_commit
    fit = json.loads(Path(a.fitted).read_text())
    phys = json.loads((ROOT / "predict/scorers/fragbde_params.json").read_text())["classes"]
    folds = sorted(fit["folds"])
    keep = [c for c in phys if all(fit["counts"][f].get(c, {}).get("n_a", 0) >= fit["min_answer_cuts"] for f in folds)]
    e_fit = {c: float(np.mean([fit["folds"][f][c] for f in folds])) for c in keep}
    rho = spearmanr([phys[c]["value"] for c in keep], [e_fit[c] for c in keep])
    rows = sorted(({"class": c, "physical": phys[c]["value"], "fitted_mean": round(e_fit[c], 1),
                    "answer_cuts_fold0_train": round(fit["counts"]["0"][c]["n_a"])} for c in keep), key=lambda r: r["fitted_mean"])
    dump({"git_commit": git_commit(), "classes": len(keep), "spearman": round(float(rho.statistic), 3),
          "p_value": round(float(rho.pvalue), 4), "by_fitted_energy": rows}, Path(a.out))


if __name__ == "__main__":
    main()
