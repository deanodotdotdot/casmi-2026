"""Experiment 1, step 6's breakdown (results/evaluation/class3-absent/exp1/README.md, "Characterisation"): the novelty
diagnostics and the oracle reach of the cohort's dev part (build/class3_absent/novelty.parquet, novelty.py) by source,
instrument stratum and chemistry class, with the dev part's composition; written to exp1/characterisation.json.

  .venv/bin/python -I benchmark/class3_absent/characterise.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd  # noqa: E402

from benchmark.class3_absent.common import BUILD, EXP1, git_commit, write_json  # noqa: E402
from benchmark.class3_absent.cohort import read_cohort  # noqa: E402
from benchmark.class3_absent.novelty import summary  # noqa: E402


def main() -> None:
    nv = pd.read_parquet(BUILD / "novelty.parquet")
    c = read_cohort(EXP1 / "cohort.json")
    dev = nv[nv["panel"] == "cohort dev"].merge(c[["molecule_key", "source", "stratum", "chem_class", "primary_lib", "in_tier1", "ranker_split", "exact_mass"]],
                                                on="molecule_key", how="left")

    def part(g):
        out = summary(g)
        out["oracle_reach"] = {"reached": int(g["oracle_reached"].sum()), "share": round(float(g["oracle_reached"].mean()), 4),
                               "with_relatives": int((g["oracle_n_relatives"] > 0).sum())}
        return out
    doc = {"git_commit": git_commit(), "cohort_dev": part(dev),
           "by_source": {k: part(g) for k, g in dev.groupby("source")},
           "by_stratum": {k: part(g) for k, g in dev.groupby("stratum")},
           "by_chem_class": {k: part(g) for k, g in dev.groupby("chem_class")},
           "by_source_and_class": {f"{s} | {k}": {"n": int(len(g)), "oracle_share": round(float(g["oracle_reached"].mean()), 4),
                                                  "nn_lib_median": round(float(g["nn_lib"].median()), 4)} for (s, k), g in dev.groupby(["source", "chem_class"])},
           "composition_dev": {"primary_lib": {k: int(v) for k, v in dev["primary_lib"].value_counts().items()},
                               "chem_class": {k: int(v) for k, v in dev["chem_class"].value_counts().items()},
                               "source": {k: int(v) for k, v in dev["source"].value_counts().items()},
                               "stratum": {k: int(v) for k, v in dev["stratum"].value_counts().items()},
                               "in_tier1": int(dev["in_tier1"].sum()), "ranker_split": {k: int(v) for k, v in dev["ranker_split"].value_counts().items()},
                               "mass_median": round(float(dev["exact_mass"].median()), 1)}}
    write_json(EXP1 / "characterisation.json", doc)


if __name__ == "__main__":
    main()
