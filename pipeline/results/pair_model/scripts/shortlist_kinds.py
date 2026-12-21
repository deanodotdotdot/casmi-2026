"""What the saved shortlists hold, by kind of candidate, and how many molecules a first run of the pair model could
train on and be read on: counts for the pair model's design (pipeline/docs/pair-model.md, sections 5 and 6). Nothing
is fitted, and no score of any pipeline is read.

  .venv/bin/python -I pipeline/results/pair_model/scripts/shortlist_kinds.py [--capture DIR] [--dataset DIR]

Reads the captures of the vendor set (`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`,
library off, the view up_to_3_spectra), made by pipeline/evaluation/answers_at_places_2_to_25/capture.py: each
molecule's shortlist (its first 100 candidates by the ranker's score) as the ranking stage drew it. For each dataset:

- **usable molecules:** the answer is shortlisted, GLACIER's term has a value for it, and the molecule has an [M+H]+
  spectrum (the capture's own spectra file); by whether the ranker trained on the molecule's measured spectra;
- **the kinds in a shortlist:** the share of the shortlisted rivals and of the shortlisted answers that are annotated
  (the stage's class), and how many rivals have the answer's formula;
- **what `sim67` saw as a simulation:** the share of the shortlisted rivals and answers whose simulated spectrum was in
  the training of `sim50` and `sim67` (`trained_simulated`). This column exists only for the members of the study set
  "Answers at places 2 to 25", so these shares are over the members' shortlists.

CASMI 2022 transfer is the external check. Only the make-up of its shortlists is counted here.

Writes pipeline/results/pair_model/shortlist_kinds.json and shortlist_kinds.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from pipeline.paths import INPUTS  # noqa: E402

CAPTURE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")  # inputs/remote_box.json's worktree
DATASET = INPUTS / "answers_at_places_2_to_25" / "dataset"
OUT = ROOT / "pipeline" / "results" / "pair_model"
DATASETS = (  # (the capture's directory, the name, development folds only)
    ("enveda_natural_products", "Enveda natural products", True),
    ("timsbench_plant_standards", "TIMS Bench plant standards", True),
    ("public_natural_products", "Public natural products", True),
    ("gnps_timstof_stress", "GNPS timsTOF stress", True),
    ("casmi2022_transfer", "CASMI 2022 transfer (the external check: the make-up only)", False),
)
PROTONATED = "[M+H]+"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, default=CAPTURE)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    args = ap.parse_args()
    t0 = time.time()
    every = pd.read_parquet(args.dataset / "all_molecules.parquet")
    members = pd.read_parquet(args.dataset / "candidates.parquet",
                              columns=["source_dataset", "shortlisted", "is_answer", "trained_simulated"])
    members = members[members["shortlisted"]]
    record = {"what": "the saved shortlists of the vendor set by kind of candidate, and the molecules a first run of the pair model could use",
              "capture": str(args.capture), "dataset": str(args.dataset), "datasets": {}}
    for directory, name, development in DATASETS:
        spectra_file = Path(json.loads((args.capture / directory / "capture.json").read_text())["inputs"]["spectra"])
        spectra = pd.read_parquet(spectra_file, columns=["molecule_id", "adduct"])
        protonated = spectra[spectra["adduct"] == PROTONATED].groupby("molecule_id").size()
        cand = pd.read_parquet(args.capture / directory / "candidates.parquet",
                               columns=["molecule_id", "formula_key", "shortlisted", "is_answer", "annotated", "raw_glacier"])
        shortlist = cand[cand["shortlisted"]]
        mols = every[every["source_dataset"] == directory].drop_duplicates("molecule_id").set_index("molecule_id")
        if development:
            mols = mols[mols["fold"].astype(str).isin(list("01234"))]
        shortlist = shortlist[shortlist["molecule_id"].isin(mols.index)]
        answers, rivals = shortlist[shortlist["is_answer"]], shortlist[~shortlist["is_answer"]]
        with_answer = pd.Index(answers[answers["raw_glacier"].notna()]["molecule_id"].unique())
        usable = with_answer.intersection(protonated.index)
        seen = mols["trained_on"].reindex(usable).astype(bool)
        answer_formula = answers.groupby("molecule_id")["formula_key"].first().rename("answer_formula")
        joined = rivals.merge(answer_formula, left_on="molecule_id", right_index=True)
        same = (joined["formula_key"] == joined["answer_formula"]).groupby(joined["molecule_id"]).sum()
        mine = members[members["source_dataset"] == directory]
        row = {"name": name, "development_folds_only": development, "molecules": int(len(mols)),
               "answer_shortlisted_with_a_glacier_value": int(len(with_answer)),
               "usable": {"molecules": int(len(usable)), "trained_on": int(seen.sum()), "never_seen": int((~seen).sum()),
                          "protonated_spectra_trained_on": int(protonated.reindex(usable[seen.to_numpy()]).sum()),
                          "protonated_spectra_never_seen": int(protonated.reindex(usable[~seen.to_numpy()]).sum())},
               "rivals_annotated": float(rivals["annotated"].mean()), "answers_annotated": float(answers["annotated"].mean()),
               "rivals_with_a_glacier_value": float(rivals["raw_glacier"].notna().mean()),
               "rivals_of_the_answers_formula_median": float(same.median()),
               "shortlists_with_under_5_rivals_of_the_answers_formula": float((same < 5).mean()),
               "members_shortlists": {"rivals_trained_simulated": float(mine[~mine["is_answer"]]["trained_simulated"].mean()),
                                      "answers_trained_simulated": float(mine[mine["is_answer"]]["trained_simulated"].mean()),
                                      "answers": int(mine["is_answer"].sum())}}
        record["datasets"][directory] = row
    record["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shortlist_kinds.json").write_text(json.dumps(record, indent=1) + "\n")
    rows = record["datasets"].values()
    lines = ["# The saved shortlists by kind of candidate, and the molecules a first run could use (22 November 2026)\n",
             "Written by [`scripts/shortlist_kinds.py`](scripts/shortlist_kinds.py) from [`shortlist_kinds.json`](shortlist_kinds.json); "
             "do not edit it by hand. Counts for [the pair model's design](../../docs/pair-model.md), sections 5 and 6. Nothing is fitted "
             "and no score is read. The shortlists are the vendor set's saved runs, library off: each molecule's first 100 candidates by "
             "the ranker's score, as the ranking stage drew them. Development folds 0 to 4, except the last row.\n",
             "**Usable molecules.** The answer is shortlisted, GLACIER's term has a value for it, and the molecule has an [M+H]+ spectrum.\n",
             "| dataset | molecules | usable | the ranker trained on them | their [M+H]+ spectra | the ranker never saw them | their [M+H]+ spectra |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        u = r["usable"]
        lines.append(f"| {r['name']} | {r['molecules']:,} | {u['molecules']:,} | {u['trained_on']:,} | {u['protonated_spectra_trained_on']:,} | "
                     f"{u['never_seen']:,} | {u['protonated_spectra_never_seen']:,} |")
    lines += ["", "**The kinds in a shortlist.** \"Annotated\" is the stage's class. The last two columns are over the shortlists of the study "
              "set's members (the answer at places 2 to 25): the share whose simulated spectrum was in the training of `sim50` and `sim67`.\n",
              "| dataset | rivals annotated | answers annotated | rivals of the answer's formula, median | rivals whose simulation `sim67` trained on | answers whose simulation `sim67` trained on |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        m = r["members_shortlists"]
        lines.append(f"| {r['name']} | {100 * r['rivals_annotated']:.0f} % | {100 * r['answers_annotated']:.0f} % | {r['rivals_of_the_answers_formula_median']:.0f} | "
                     f"{100 * m['rivals_trained_simulated']:.0f} % | {100 * m['answers_trained_simulated']:.0f} % of {m['answers']:,} |")
    (OUT / "shortlist_kinds.md").write_text("\n".join(lines) + "\n")
    print((OUT / "shortlist_kinds.md").read_text())


if __name__ == "__main__":
    main()
