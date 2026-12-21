"""The formula stages on the competition's placeholder test file, reading its raw spectra (what every run did until the
spectra step existed, the Kaggle submission of 10 November 2026 among them) against reading them cleaned once by
clean/peaks.py (the spectra step, pipeline/spectra/). For the record, not as a gate: the user decided on 10 November
2026 that cleaning is the pipeline's first step whatever this reads.

  .venv/bin/python -I pipeline/results/spectra/scripts/raw_against_cleaned.py [--out build/spectra_compare]

The placeholder test.parquet is 1,213 rows of the enveda-180 training library for 400 molecules; their structures are
build/predict/placeholder_answers.parquet (not held out: the held-out list is of tier-1 molecules). Two runs of
pipeline/run.py with --precision-decimals 4 and no library: `raw` passes the file through as if it were cleaned (the
formula stages read the raw peaks, the behaviour until now), `cleaned` cleans it first. Per run: the isomer stage's
statuses; how often the answer's formula is first and among the 20 handed on (its place among the formulas with a known
structure, by the scorer's llr); the answer among the candidates; the ranking stage's place of the answer without the
library (MRR@25, hit@1), and how many of the answers among the candidates are annotated or have a PubMed record (the
class prior's view of them). The answers' formulas and competition keys are computed here with RDKit from their SMILES.
Also: whether the cleaned rows equal the cleaned reference table's own enveda-180 rows peak for peak (the step cleans as
the table was cleaned), and that the columns the enumerator reads are unchanged.

Writes pipeline/results/spectra/raw_against_cleaned.json and .csv (one row per molecule).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import run as chain  # noqa: E402
from pipeline.formula.rules import pack_keys, parse_formula  # noqa: E402

TEST = ROOT / "data" / "competition" / "test.parquet"
ANSWERS = ROOT / "build" / "predict" / "placeholder_answers.parquet"
TABLE = ROOT / "build" / "clean" / "combined.parquet"
RESULTS = ROOT / "pipeline" / "results" / "spectra"
RUNS = {"raw": "cleaned", "cleaned": "raw"}  # the reading -> run.py's --spectra-state (raw read as if cleaned; raw cleaned once)


def answers() -> pd.DataFrame:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from pipeline.formula_to_isomer.structures import competition_key
    RDLogger.DisableLog("rdApp.*")
    a = pq.read_table(ANSWERS).to_pandas()
    formula, key, fkey = [], [], []
    for s in a.smiles:
        m = Chem.MolFromSmiles(s)
        f = CalcMolFormula(m) if m is not None else None
        c = parse_formula(f) if f and "+" not in f and "-" not in f else None
        formula.append(f); key.append(competition_key(s)); fkey.append(int(pack_keys(c)[0]) if c is not None else -1)
    return a.assign(formula=formula, key=key, formula_key=fkey)


def reading(out: Path, a: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    mols = pq.read_table(out / "formula_to_isomer" / "molecules.parquet").to_pandas().set_index("molecule_id")
    from pipeline.isomer_rank import score
    c = pq.read_table(out / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "formula_key", "formula_rank", "key", "pmid_count",
                                                                              *score.ANNOTATION_FLAGS]).to_pandas()
    taken = c.drop_duplicates(["molecule_id", "formula_key"]).set_index(["molecule_id", "formula_key"]).formula_rank
    r = pq.read_table(out / "isomer_rank" / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
    place = r.merge(a[["molecule_id", "key"]], on=["molecule_id", "key"]).set_index("molecule_id")["rank"]
    hit = c.merge(a[["molecule_id", "key"]], on=["molecule_id", "key"])
    found = hit.molecule_id
    annotated = score.annotated({f: hit[f].to_numpy() for f in score.ANNOTATION_FLAGS})
    fr = pd.Series([taken.get((m, k), np.nan) for m, k in zip(a.molecule_id, a.formula_key)], index=a.molecule_id)
    rank_mols = pq.read_table(out / "formula_rank" / "molecules.parquet").to_pandas().set_index("molecule_id")
    d = pd.DataFrame({"status": a.molecule_id.map(mols.status).values, "answer_formula_rank": fr.values,
                      "answer_among_candidates": a.molecule_id.isin(set(found)).values, "place_nolib": a.molecule_id.map(place).values,
                      "n_spectra_usable": a.molecule_id.map(rank_mols.n_spectra_usable).values}, index=a.molecule_id)
    rr = np.where(d.place_nolib <= 25, 1.0 / d.place_nolib, 0.0)
    rr[np.isnan(d.place_nolib)] = 0.0
    n = len(d)
    summary = {"molecules": n, "by_status": {k: int(v) for k, v in d.status.value_counts().items()},
               "molecules_with_a_spectrum_the_scorer_cannot_use": int((d.n_spectra_usable < a.molecule_id.map(rank_mols.n_spectra).values).sum()),
               "answer_formula_first": int((d.answer_formula_rank == 1).sum()), "answer_formula_in_the_20": int(d.answer_formula_rank.notna().sum()),
               "answer_among_candidates": int(d.answer_among_candidates.sum()),
               "ranking_stage_without_library": {"mrr@25": round(float(rr.mean()), 4), "hit@1": round(float((d.place_nolib == 1).mean()), 4),
                                                 "answers_in_the_first_100": int(d.place_nolib.notna().sum())},
               "answers_among_candidates_annotated": int(annotated.sum()), "answers_among_candidates_with_a_pubmed_record": int((hit.pmid_count > 0).sum())}
    summary["shares"] = {k: round(summary[k] / n, 4) for k in ("answer_formula_first", "answer_formula_in_the_20", "answer_among_candidates")}
    return summary, d


def same_as_table(cleaned: Path) -> dict:
    """The cleaned placeholder rows against the cleaned table's enveda-180 rows of the same precursor and adduct."""
    t = pq.read_table(cleaned, columns=["precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    ref = pq.read_table(TABLE, columns=["ingest_lib", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"],
                        filters=[("ingest_lib", "==", "enveda-180")]).to_pandas()
    by = {}
    for r in ref.itertuples():
        by.setdefault(round(r.precursor_mz, 6), []).append((np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities)))
    with_rows = equal = 0
    for r in t.itertuples():
        rows = by.get(round(r.precursor_mz, 6), [])
        with_rows += bool(rows)
        equal += any(np.array_equal(m, np.asarray(r.ms2_mzs)) and np.array_equal(i, np.asarray(r.ms2_normalized_intensities)) for m, i in rows)
    return {"rows": int(len(t)), "with_an_enveda_180_row_of_the_same_precursor": int(with_rows), "equal_peak_for_peak_to_one": int(equal)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "build" / "spectra_compare"))
    a_ = ap.parse_args()
    t0 = time.time()
    a = answers()
    record = {"what": "the formula stages on the placeholder test file, reading raw spectra against reading them cleaned once (pipeline/results/spectra/scripts/raw_against_cleaned.py)",
              "spectra": str(TEST), "answers": str(ANSWERS), "answers_unparsed_formula": int((a.formula_key < 0).sum()),
              "chain": "pipeline/run.py --precision-decimals 4, no library", "readings": {}, "runs": {}}
    per = {}
    for name, state in RUNS.items():
        out = Path(a_.out) / name
        t1 = time.time()
        recs = chain.run(TEST, out, precision_decimals=4, spectra_state=state, reference=None, log=lambda *x: None)
        record["runs"][name] = {"out": str(out), "spectra_state": state, "spectra_read": recs["formula"]["input"]["spectra"],
                                "spectra_sha256": recs["formula"]["input"]["spectra_sha256"], "spectra_step": recs["spectra"]["counts"],
                                "seconds": round(time.time() - t1, 1), "formula_counts": {k: recs["formula"]["counts"][k] for k in ("spectra", "unknown_adduct", "bad_precursor", "out_of_range")},
                                "git_commit": recs["spectra"]["git_commit"]}
        record["readings"][name], per[name] = reading(out, a)
        print(name, json.dumps(record["readings"][name]), flush=True)
    raw, cl = per["raw"], per["cleaned"]
    record["paired"] = {"formula_first_only_raw": int(((raw.answer_formula_rank == 1) & (cl.answer_formula_rank != 1)).sum()),
                        "formula_first_only_cleaned": int(((cl.answer_formula_rank == 1) & (raw.answer_formula_rank != 1)).sum()),
                        "formula_rank_changed": int((raw.answer_formula_rank.fillna(-1) != cl.answer_formula_rank.fillna(-1)).sum()),
                        "enumerator_formulas_identical": bool(record["runs"]["raw"]["formula_counts"] == record["runs"]["cleaned"]["formula_counts"])}
    # the enumerator reads molecule_id, adduct and precursor_mz only: the same formula table either way
    fa = pq.read_table(Path(a_.out) / "raw" / "formula" / "molecules.parquet").drop_columns(["seconds"])
    fb = pq.read_table(Path(a_.out) / "cleaned" / "formula" / "molecules.parquet").drop_columns(["seconds"])
    record["paired"]["enumerator_molecules_identical"] = bool(fa.equals(fb))
    record["cleaned_against_the_table"] = same_as_table(Path(a_.out) / "cleaned" / "spectra" / "spectra.parquet")
    record["seconds"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw.add_suffix("_raw").join(cl.add_suffix("_cleaned")).reset_index().to_csv(RESULTS / "raw_against_cleaned.csv", index=False)
    (RESULTS / "raw_against_cleaned.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("paired", "cleaned_against_the_table")}, indent=1))


if __name__ == "__main__":
    main()
