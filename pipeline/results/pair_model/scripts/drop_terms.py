"""What the formula's term and the ranker's cosine do in the final score, once the shortlist is drawn: a diagnostic for
the pair model's design (pipeline/docs/pair-model.md, section 1). Nothing is fitted and no weight is changed.

  .venv/bin/python -I pipeline/results/pair_model/scripts/drop_terms.py [--capture DIR] [--molecules FILE]

Reads the captures of the vendor set (`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`,
library off, the view up_to_3_spectra), made by pipeline/evaluation/answers_at_places_2_to_25/capture.py: for each
molecule's shortlist (its first 100 candidates by the ranker's score) the prior and every weighted term of the score.
It orders each shortlist again by the sum of some of the terms and reads MRR@25 of the answer's place among the
shortlisted candidates (0 when the answer is not shortlisted or stands beyond place 25). Ties keep the saved order.

The variants: the full score; without the formula's term; without the ranker's cosine; without both (the score of a
pipeline that uses the two only to draw the shortlist); and the evidence terms alone (GLACIER's cosine, the fragment
and loss terms, the analogue term: no prior, no formula, no ranker's cosine).

Writes pipeline/results/pair_model/drop_terms.json and drop_terms.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from pipeline.paths import INPUTS  # noqa: E402

CAPTURE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")  # inputs/remote_box.json's worktree
MOLECULES = INPUTS / "answers_at_places_2_to_25" / "dataset" / "all_molecules.parquet"
OUT = ROOT / "pipeline" / "results" / "pair_model"
TERMS = ["prior", "formula", "spectral", "simulated", "fragment", "analogue"]  # the capture's weighted terms; their sum is the score
VARIANTS = {
    "the full score": TERMS,
    "without the formula's term": [t for t in TERMS if t != "formula"],
    "without the ranker's cosine": [t for t in TERMS if t != "spectral"],
    "without both": [t for t in TERMS if t not in ("formula", "spectral")],
    "the evidence terms alone (no prior)": ["simulated", "fragment", "analogue"],
}
DATASETS = (  # (the capture's directory, the name, which molecules)
    ("enveda_natural_products", "Enveda natural products", "all"),
    ("timsbench_plant_standards", "TIMS Bench plant standards", "all"),
    ("public_natural_products", "Public natural products, never seen by the ranker, folds 0 to 4", "development, never seen"),
    ("casmi2022_transfer", "CASMI 2022 transfer, never seen by the ranker (the external check: a look, nothing fitted)", "never seen"),
)
BOOT, SEED = 2000, 0


def reciprocal_ranks(shortlist: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Per molecule, 1 / the answer's place among the shortlisted candidates ordered by the sum of `columns`; 0 beyond 25."""
    s = shortlist[columns].fillna(0.0).sum(axis=1).to_numpy()
    d = shortlist.assign(_s=s).sort_values(["molecule_id", "_s", "rank"], ascending=[True, False, True], kind="stable")
    d["_place"] = d.groupby("molecule_id").cumcount() + 1
    place = d[d["is_answer"]].groupby("molecule_id")["_place"].min()
    return (1.0 / place).where(place <= 25, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, default=CAPTURE)
    ap.add_argument("--molecules", type=Path, default=MOLECULES)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    every = pd.read_parquet(args.molecules)
    record = {"what": "the vendor set's shortlists ordered again with terms left out of the final score; MRR@25 among the shortlisted candidates",
              "capture": str(args.capture), "molecules": str(args.molecules), "bootstrap": BOOT, "seed": SEED, "datasets": {}}
    lines = []
    for directory, name, which in DATASETS:
        cand = pd.read_parquet(args.capture / directory / "candidates.parquet",
                               columns=["molecule_id", "formula_key", "rank", "is_answer", "shortlisted", "score"] + TERMS)
        mols = every[every["source_dataset"] == directory]
        if which != "all":
            mols = mols[~mols["trained_on"]]
        if which.startswith("development"):
            mols = mols[mols["fold"].astype(str).isin(list("01234"))]
        ids = pd.Index(mols["molecule_id"].unique())
        residual = float((cand[TERMS].fillna(0.0).sum(axis=1) - cand["score"]).abs().max())
        if residual > 1e-9:
            raise SystemExit(f"{directory}: the terms do not sum to the score (largest difference {residual})")
        shortlist = cand[cand["shortlisted"] & cand["molecule_id"].isin(ids)]
        formulas = shortlist.groupby("molecule_id")["formula_key"].nunique()
        answer_formula = shortlist[shortlist["is_answer"]].groupby("molecule_id")["formula_key"].first().rename("answer_formula")
        first25 = shortlist.sort_values("rank").groupby("molecule_id").head(25).merge(answer_formula, left_on="molecule_id", right_index=True)
        other = float((first25["formula_key"] != first25["answer_formula"]).groupby(first25["molecule_id"]).sum().mean())  # molecules with a shortlisted answer
        rows, base = {}, None
        for variant, columns in VARIANTS.items():
            r = reciprocal_ranks(shortlist, columns).reindex(ids).fillna(0.0).to_numpy()
            row = {"mrr25": float(r.mean())}
            if base is None:
                base = r
            else:
                d = r - base
                lo, hi = np.quantile(d[rng.integers(0, len(d), (BOOT, len(d)))].mean(axis=1), [0.025, 0.975])
                row.update({"difference": float(d.mean()), "interval": [float(lo), float(hi)], "up": int((d > 0).sum()), "down": int((d < 0).sum())})
            rows[variant] = row
        record["datasets"][directory] = {"name": name, "molecules": int(len(ids)), "variants": rows,
                                         "shortlists_with_more_than_one_formula": float((formulas > 1).mean()),
                                         "first_25_of_another_formula_than_the_answer": other}
        lines.append(f"\n**{name}** ({len(ids):,} molecules; {100 * (formulas > 1).mean():.0f} % of the shortlists hold more than one formula; "
                     f"of the saved order's first 25 candidates, {other:.1f} on average are of another formula than the answer)\n")
        lines.append("| the final score | MRR@25 | paired difference | up | down |\n|---|---:|---|---:|---:|")
        for variant, row in rows.items():
            if "difference" in row:
                lines.append(f"| {variant} | {row['mrr25']:.3f} | {row['difference']:+.3f} [{row['interval'][0]:+.3f}, {row['interval'][1]:+.3f}] | {row['up']} | {row['down']} |")
            else:
                lines.append(f"| {variant} | {row['mrr25']:.3f} | | | |")
    record["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "drop_terms.json").write_text(json.dumps(record, indent=1) + "\n")
    head = ("# The formula's term and the ranker's cosine in the final score: what leaving them out costs today (21 November 2026)\n\n"
            "Written by [`scripts/drop_terms.py`](scripts/drop_terms.py) from [`drop_terms.json`](drop_terms.json); do not edit it by hand. "
            "A diagnostic for [the pair model's design](../../docs/pair-model.md), section 1. Nothing is fitted.\n\n"
            "Each molecule's shortlist (its first 100 candidates by the ranker's score) of the vendor set's saved runs, library off, "
            "is ordered again by the sum of some of the score's terms. MRR@25 is of the answer's place among the shortlisted candidates. "
            "\"Without both\" is the score of a pipeline that uses the formula's score and the ranker's cosine only to draw the shortlist. "
            "The evidence terms are GLACIER's cosine, the fragment and loss terms and the analogue term, standing in for the pair model. "
            "Intervals: 95 %, 2,000 bootstrap draws over molecules.\n")
    (OUT / "drop_terms.md").write_text(head + "\n".join(lines) + "\n")
    print((OUT / "drop_terms.md").read_text())


if __name__ == "__main__":
    main()
