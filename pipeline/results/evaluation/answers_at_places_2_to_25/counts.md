# Answers at places 2 to 25: the counts of the build

Written by `pipeline/evaluation/answers_at_places_2_to_25/build.py`; do not edit it by hand. [The dataset's page](../../../evaluation/answers_at_places_2_to_25/README.md) says what the dataset is.

- **Built:** 2026-11-20T12:29:15Z, from commit `adeb49bc`.
- **The rule:** the best-placed accepted answer stands at places 2 to 25 among all the molecule's candidates, in the order of the ranking stage with the set of weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable, the view up_to_3_spectra and the library off.
- **Members:** 2,804 molecules, 2,755 distinct identity groups.

## Where the answer stands, per source dataset

Every enrolled molecule of each source dataset, by the place of its answer. Only the column "places 2 to 25" is in the dataset.

| Source dataset | Enrolled | Place 1 | Places 2 to 25 | Beyond place 25 | Answer not a candidate | No candidates |
|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | 130 | **34** | 5 | 2 | 0 |
| TIMS Bench plant standards | 17 | 14 | **3** | 0 | 0 | 0 |
| CASMI 2022 transfer | 468 | 165 | **198** | 97 | 7 | 1 |
| CASMI 2017 | 164 | 76 | **73** | 14 | 0 | 1 |
| Public natural products | 3,332 | 2,086 | **1,060** | 126 | 59 | 1 |
| GNPS timsTOF stress | 8,033 | 5,561 | **1,436** | 325 | 698 | 13 |
| All | 12,185 | 8,032 | 2,804 | 567 | 766 | 16 |

## The members

| | Enveda natural products | TIMS Bench plant standards | CASMI 2022 transfer | CASMI 2017 | Public natural products | GNPS timsTOF stress | All |
|---|---:|---:|---:|---:|---:|---:|---:|
| Molecules | 34 | 3 | 198 | 73 | 1,060 | 1,436 | 2,804 |
| In folds 0 to 4 | 34 | 3 | 0 | 0 | 1,030 | 1,435 | 2,502 |
| In the external-check fold | 0 | 0 | 198 | 73 | 30 | 1 | 302 |
| The ranker was trained on the molecule | 0 | 0 | 16 | 46 | 744 | 778 | 1,584 |
| The ranker never saw the molecule | 34 | 3 | 182 | 27 | 316 | 658 | 1,220 |
| The answer is an annotated candidate | 34 | 3 | 117 | 71 | 1,039 | 322 | 1,586 |
| The query has an [M+H]+ spectrum | 26 | 3 | 57 | 65 | 577 | 1,373 | 2,101 |
| The first candidate has the answer's formula | 34 | 3 | 191 | 73 | 1,049 | 1,260 | 2,610 |
| The answer is at places 2 to 5 | 30 | 3 | 117 | 48 | 799 | 1,060 | 2,057 |
| The answer is at places 6 to 25 | 4 | 0 | 81 | 25 | 261 | 376 | 747 |

## The checks

- passed: molecule ids are unique
- passed: every place is from 2 to 25
- passed: one row per candidate key
- passed: every candidate up to the answer's place is kept
- passed: the answer's row stands at the recorded place
- passed: every molecule has a query spectrum
- passed: every molecule has a cleaned spectrum
- passed: the cleaned spectra are the query file's
- passed: the query file has the competition's columns only
- passed: every molecule has a solution row
- passed: no accepted answer is a held-out identity
- passed: the organiser metric gives the mean of 1/place on every source dataset
