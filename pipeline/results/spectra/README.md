# Measurements for the spectra step

The [spectra step](../../spectra/README.md) cleans a raw spectra file once with `clean/peaks.py`, and every stage reads
that file. Until it existed (10 November 2026) the formula stages read the competition's raw `test.parquet` as it is,
while the dev tiers they were validated on are rows of the cleaned table; only the ranking stage cleaned the spectra,
for its library search. The user decided the same day that cleaning is the pipeline's first step whatever a
measurement says; this one is for the record, and tells what the Kaggle submission of 10 November 2026 ran on.

```sh
.venv/bin/python -I pipeline/results/spectra/scripts/raw_against_cleaned.py     # about 25 s; build/spectra_compare/
```

| file | what it holds |
|---|---|
| `raw_against_cleaned.json` | `pipeline/run.py` twice on the placeholder `data/competition/test.parquet` (`--precision-decimals 4`, no library): the formula stages reading the raw peaks, and reading them cleaned once. Per reading: the isomer stage's statuses, the answer's formula first and among the 20 handed on, the answer among the candidates, the ranking stage's MRR@25 without the library, how many answers among the candidates are annotated or have a PubMed record; the paired changes; the cleaned rows against the cleaned table's own `enveda-180` rows. |
| `raw_against_cleaned.csv` | One row per molecule: status, the answer's formula rank among the formulas with a known structure, whether the answer is among the candidates, its place without the library, the scorer's usable spectra; under each reading. |

The placeholder file is 1,213 rows of the `enveda-180` training library for 400 molecules; their structures are
`build/predict/placeholder_answers.parquet`. They are not held out (the held-out list is of tier-1 molecules).

## What it says (10 November 2026)

| reading | `full` / `short` | answer's formula first | among the 20 | answer among the candidates |
|---|---:|---:|---:|---:|
| raw peaks (the behaviour until now) | 246 / 154 | 173 (43.3 %) | 384 (96.0 %) | 384 |
| cleaned once (the spectra step) | 246 / 154 | 173 (43.3 %) | 384 (96.0 %) | 384 |

- **Cleaning first changes nothing in aggregate on this file.** The enumerator's output is identical (it reads the
  precursor and the adduct, which cleaning never touches); the scorer's rank of the answer's formula moves for 7 of the
  400 molecules, first under one reading and not the other for 1 each way; no molecule loses a usable spectrum and none
  changes status. The scorer reads only peaks at 1 % of the base peak or more, the 40 strongest below the precursor, so
  cleaning's floor and cap do not reach it; what remains is the merge of points within 20 ppm.
- **Cleaning does change the spectra**: 1,132 of 1,213 rows, 400,707 peaks in and 89,790 out, none emptied. 1,210 of
  the cleaned rows equal a row of the cleaned table's `enveda-180` copy peak for peak: the step cleans as the table was
  cleaned.
- **Not a reading of the ranking stage.** Without the library its MRR@25 on this file is 0.0002 either way: none of
  the 384 answers among the candidates is annotated (every one is `in_library` only, which the class rule does not
  read) and 10 have a PubMed record, so the spectrum-blind prior puts them low, as it does the PubChem-only GNPS uploads
  ([isomer_rank recall](../isomer_rank/recall.md)). With the library each placeholder molecule finds its own spectra in
  the reference file, so this file cannot read the library rule either.
