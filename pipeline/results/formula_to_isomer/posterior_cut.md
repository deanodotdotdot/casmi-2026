# The lookup's posterior, its confidence and the cut by share

2026-11-11. Written by `scripts/posterior_cut.py render` from [`posterior_cut.json`](posterior_cut.json) and [`posterior_cut_external.json`](posterior_cut_external.json), so every figure is the records'.
The model and the code: [`pipeline/formula_to_isomer/posterior.py`](../../formula_to_isomer/posterior.py); the stage's page:
[pipeline/formula_to_isomer](../../formula_to_isomer/README.md).

## What was read

- **The molecules**: the 11,423 molecules of folds 0 to 4 of the [evaluation datasets](../evaluation/README.md) (build `1bf0c7c7a888f90f`), in the
  three-spectrum view: Enveda natural products 168, GNPS timsTOF stress 8,012, Public natural products 3,226, TIMS Bench plant standards 17. The external-check fold is read once, at the end.
- **The runs**: each dataset's scoring-stage output of the [pipeline's reading of 11 November 2026](../evaluation/pipeline_readings/submitted_2026-11-11/pipeline_readings.md), read through the stage's own
  `read` and `cut`. Nothing was run again.
- **The target**: is the answer's formula among the formulas handed on? On these datasets a formula handed on always brings the answer with it.
- **Every molecule counts** in every denominator, with or without a scored formula.

## Where the answer's formula is

Its place among its molecule's scored formulas that have a known structure, in the scorer's order:

| first | in the 20 | at 21 to 50 | at 51 to 100 | beyond 100 | not scored at all |
|---:|---:|---:|---:|---:|---:|
| 40.6 % | 83.2 % | 8.8 % | 3.8 % | 1.5 % | 2.7 % |

The fixed cut of 20 loses 16.8 % of the answers. 12.6 % sit between places 21 and 100: a deeper cut reaches them.
2.7 % have no score at all (the enumerator did not write the formula, or the molecule has no usable spectrum): no cut reaches those.

## The posterior

`posterior(f) = n(f) · exp(A · llr(f))`, normalised over the molecule's scored formulas with a known structure. `n(f)` is the number of known
structures filed under the formula: every known structure is equally likely before the spectra are read. `A` is the one fitted number.

- **A = 4.80**, shipped as **4.8**: the maximum of the mean log posterior of the answer's formula, each dataset group weighted equally.
- On one group alone: timsTOF natural products (Enveda, TIMS Bench) 6.42; public natural products 6.36; GNPS timsTOF uploads 3.07.
- With every molecule weighted equally: 3.78 (the GNPS uploads are 70.1 % of the molecules).
- With one fold left out: 4.81, 4.82, 4.80, 4.84, 4.71.
- **The groups do not agree on A.** Clean spectra with exact precursors want a sharper posterior than the GNPS uploads. The shipped value sits
  between them; the confidence below is therefore too low on the clean sets and too high on the uploads.

## The cut by share against the fixed cut

The cut by share hands on a formula while the posterior of one of its structures is at least `min_share`: the first formula always, at most
100. **min_share = 1.4e-05** is the threshold at which it hands on as many candidates in all as the fixed cut of 20 (exactly: 1.38e-05).

| cut | answer's formula handed on | formulas per molecule (mean) | (p90) | candidates per molecule (mean) | (median) | (p90) |
|---|---:|---:|---:|---:|---:|---:|
| the first 10 | 74.3 % | 9.6 | 10 | 4,252 | 1,844 | 11,912 |
| the first 20 (the stage's default) | 83.2 % | 17.9 | 20 | 5,486 | 3,269 | 13,939 |
| the first 30 | 87.5 % | 24.9 | 30 | 6,213 | 4,140 | 14,819 |
| the first 50 | 92.0 % | 36.1 | 50 | 7,000 | 5,296 | 15,604 |
| the first 100 | 95.8 % | 53.0 | 100 | 7,694 | 6,477 | 16,069 |
| by share, min_share 0.00014 | 74.2 % | 17.4 | 56 | 2,419 | 1,450 | 5,099 |
| by share, min_share 4.2e-05 | 88.4 % | 28.4 | 100 | 4,210 | 3,085 | 9,263 |
| **by share, min_share 1.4e-05** | 93.3 % | 36.6 | 100 | 5,473 | 4,236 | 11,928 |
| by share, min_share 4.7e-06 | 94.7 % | 42.2 | 100 | 6,328 | 5,066 | 13,601 |
| by share, min_share 1.4e-06 | 95.3 % | 46.1 | 100 | 6,912 | 5,630 | 14,627 |

At the same number of candidates the cut by share hands on the answer's formula for **93.3 %** of the molecules, the fixed cut for
**83.2 %**. It gives few formulas where the scorer is decisive and up to 100 where the scores are flat.

By dataset (the answer's formula handed on; candidates per molecule, median):

| dataset | molecules | the first 20 | candidates | by share | candidates | the first 100 | candidates |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 168 | 98.2 % | 3,576 | 98.8 % | 2,988 | 100.0 % | 5,790 |
| TIMS Bench plant standards | 17 | 100.0 % | 4,894 | 100.0 % | 4,562 | 100.0 % | 10,475 |
| Public natural products | 3,226 | 92.9 % | 2,484 | 98.2 % | 2,726 | 99.0 % | 5,000 |
| GNPS timsTOF stress | 8,012 | 78.9 % | 3,616 | 91.1 % | 5,000 | 94.4 % | 7,347 |

Over the 9,606 molecules whose structure a database other than the spectral libraries holds (what the hidden test can hold): 84.2 % under the first 20, 95.3 % by share.

**The cut does not depend much on A.** With the threshold set again to the same number of candidates:

| A | min_share at the same candidates | answer's formula handed on |
|---:|---:|---:|
| 3 | 3.4e-05 | 93.5 % |
| 4 | 2.1e-05 | 93.4 % |
| 5 | 1.2e-05 | 93.3 % |
| 6.5 | 4.9e-06 | 92.9 % |

## The confidence

A molecule's confidence is the posterior on the formulas handed on. It is read here under the fixed cut of 20, with A fitted without the molecule's fold.

- **It ranks the molecules**: AUC 0.825 for "the answer's formula is handed on" (Enveda natural products 0.881, Public natural products 0.861, GNPS timsTOF stress 0.825).
- **It is close to a probability on the whole**: the answer's formula is handed on for 83.2 % of the molecules, and the mean confidence is 88.4 %.

| confidence | molecules | answer's formula handed on | mean confidence |
|---|---:|---:|---:|
| 0 to 0.5 | 853 | 34.0 % | 34.5 % |
| 0.5 to 0.7 | 885 | 54.7 % | 60.8 % |
| 0.7 to 0.9 | 1,709 | 73.6 % | 81.6 % |
| 0.9 to 0.97 | 1,436 | 85.9 % | 94.0 % |
| 0.97 to 0.995 | 1,399 | 92.9 % | 98.6 % |
| 0.995 to 1 | 5,141 | 96.0 % | 100.0 % |

The highest bin stops short of its confidence because 2.7 % of the answers have no score: the posterior is over the scored formulas, and it
cannot see a formula that is not there.

**By dataset it is off in level**, the price of one A for unlike spectra. With A fitted without the dataset's own group:

| dataset | molecules | answer's formula handed on | mean confidence | AUC |
|---|---:|---:|---:|---:|
| Enveda natural products | 168 | 98.2 % | 94.8 % | 0.883 |
| TIMS Bench plant standards | 17 | 100.0 % | 97.8 % | - |
| Public natural products | 3,226 | 92.9 % | 87.1 % | 0.856 |
| GNPS timsTOF stress | 8,012 | 78.9 % | 91.9 % | 0.819 |

**Under the cut by share the confidence says little** (AUC 0.620): the cut has already spent it. What it still misses is mostly the answers
without a score, which the posterior does not see.

## The external check

Read once, on 2026-11-11, with the shipped A = 4.8 and min_share = 1.4e-05; nothing was fitted or chosen on it. 762 molecules: CASMI 2017 164, CASMI 2022 transfer 468, Enveda natural products 3, GNPS timsTOF stress 21, Public natural products 106.

| cut | answer's formula handed on | candidates per molecule (mean) | (median) | Public natural products | CASMI 2022 transfer | CASMI 2017 |
|---|---:|---:|---:|---:|---:|---:|
| the first 20 | 95.4 % | 4,427 | 2,789 | 95.3 % | 95.9 % | 97.6 % |
| the first 50 | 98.0 % | 5,392 | 4,536 | 98.1 % | 98.3 % | 98.2 % |
| the first 100 | 99.0 % | 5,830 | 5,383 | 98.1 % | 99.2 % | 99.4 % |
| **by share** | 98.3 % | 3,982 | 3,000 | 98.1 % | 98.3 % | 99.4 % |

The confidence under the fixed cut of 20: AUC 0.914; the answer's formula handed on for 95.4 %, mean confidence 90.7 %.

| confidence | molecules | answer's formula handed on | mean confidence |
|---|---:|---:|---:|
| 0 to 0.5 | 42 | 64.3 % | 30.1 % |
| 0.5 to 0.7 | 38 | 86.8 % | 60.1 % |
| 0.7 to 0.9 | 100 | 90.0 % | 81.4 % |
| 0.9 to 0.97 | 105 | 95.2 % | 94.2 % |
| 0.97 to 0.995 | 99 | 100.0 % | 98.5 % |
| 0.995 to 1 | 378 | 100.0 % | 100.0 % |

## Through the ranking stage

The lookup's reading above counts formulas. This one asks what the ranking stage, unchanged, makes of the candidates: the isomer stage is run with
`--cut share` on each dataset's scores and the ranking stage with the library off on its candidates; the fixed cut's side is the evaluation run's own
output. Folds 0 to 4; MRR@25 over every molecule, the difference paired by molecule with its 95 % interval
([`cut_through_ranking.json`](cut_through_ranking.json), `scripts/cut_through_ranking.py`).

| dataset | molecules | candidates per molecule (mean): first 20 | by share | tier | MRR@25: first 20 | by share | difference | hit@25: first 20 | by share | hit@100: first 20 | by share |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | 168 | 5,484 | 4,626 | 0 | 0.752 | 0.754 | +0.002 [+0.000, +0.006] | 95.2 % | 95.8 % | 97.0 % | 97.6 % |
| Enveda natural products | 168 | 5,484 | 4,626 | 1 | 0.567 | 0.570 | +0.003 [-0.001, +0.009] | 93.5 % | 93.5 % | 97.6 % | 98.2 % |
| TIMS Bench plant standards | 17 | 8,073 | 6,672 | 0 | 0.760 | 0.760 | +0.000 [+0.000, +0.000] | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| TIMS Bench plant standards | 17 | 8,073 | 6,672 | 1 | 0.564 | 0.564 | +0.000 [+0.000, +0.000] | 94.1 % | 94.1 % | 100.0 % | 100.0 % |
| Public natural products | 3,226 | 4,159 | 4,050 | 0 | 0.346 | 0.359 | +0.013 [+0.010, +0.017] | 76.8 % | 80.8 % | 89.0 % | 94.1 % |
| Public natural products | 3,226 | 4,159 | 4,050 | 1 | 0.568 | 0.600 | +0.032 [+0.026, +0.038] | 86.7 % | 91.7 % | 91.3 % | 96.6 % |
| Public natural products, molecules the ranker never saw | 844 |  |  | 1 | 0.417 | 0.430 | +0.013 [+0.008, +0.020] | 81.3 % | 85.0 % | 89.8 % | 94.1 % |
| GNPS timsTOF stress | 8,012 | 6,015 | 6,061 | 0 | 0.296 | 0.327 | +0.031 [+0.028, +0.035] | 44.0 % | 51.4 % | 51.3 % | 59.7 % |

Tier 1's figures on molecules the archived ranker was trained on are in-sample for that ranker ([the evaluation page](../evaluation/pipeline_readings.md));
the rows over the molecules it never saw are the ones to read. The ranking stage's weights were fitted on lists cut at 20 and are not refitted here.

## The refit test: should the cut by share be the default?

The ranking stage's weights were fitted on lists cut at 20. Here they are fitted again on the cut by share's lists, by the same procedure (`pipeline/isomer_rank/fit.py`:
the same sets, weighting, penalty and five folds). **That procedure fits and reads on the legacy dev tiers, not on the evaluation datasets**, so this table is on
them (`pipeline/isomer_rank/recall.py`: each molecule with weights fitted without its fold); the evaluation datasets follow in the next section. Each reading is set
against the committed reading of the fixed cut, paired by molecule ([`refit_share.json`](refit_share.json), `scripts/refit_on_share.py`; the fits and readings
themselves are in [`refit_share/`](refit_share/)). No molecule of the legacy tiers was seen by the archived ranker. "Tier 0" and "tier 1" in the column heads are the
ranking stage's two tiers: without and with the ranker.

| weights fitted on | tier 0: a | λ | tier 1: a | λ | b | molecules of the fit |
|---|---:|---:|---:|---:|---:|---:|
| the fixed cut's lists (shipped) | 3.645 | 0.0930 | 1.591 | 0.0119 | 24.43 | 3,772 |
| the cut by share's lists | 3.891 | 0.0999 | 2.429 | 0.0180 | 24.48 | 3,967 |

The fit has more molecules because more answers are among the candidates. Under tier 1 the formula's weight rises by half: deeper lists hold formulas with
low scores, and the fit leans on the score to keep them down.

MRR@25, the fixed cut with its weights → the cut by share with its weights (the difference, paired, with its 95 % interval):

| set | molecules | answer among the candidates | tier 0: library off | no public spectrum | with public spectra | tier 1: library off | no public spectrum | with public spectra |
|---|---:|---|---|---|---|---|---|---|
| **legacy tier 1, test-like**: the 188 molecules of Enveda natural products and TIMS Bench plant standards | 188 | 98.4 % → 98.9 % | 0.749 → 0.752 (+0.003 [+0.000, +0.008]) | 0.635 → 0.638 (+0.003 [+0.000, +0.008]) | 0.847 → 0.853 (+0.005 [+0.000, +0.016]) | 0.572 → 0.596 (+0.024 [+0.012, +0.039]) | 0.504 → 0.525 (+0.021 [+0.010, +0.036]) | 0.811 → 0.818 (+0.007 [-0.000, +0.020]) |
| legacy tier 1, timsTOF GNPS uploads that a database lists | 948 | 89.6 % → 95.2 % | 0.407 → 0.426 (+0.019 [+0.011, +0.027]) | 0.386 → 0.404 (+0.018 [+0.011, +0.026]) | 0.683 → 0.727 (+0.044 [+0.030, +0.061]) | 0.491 → 0.529 (+0.038 [+0.023, +0.052]) | 0.467 → 0.507 (+0.040 [+0.025, +0.055]) | 0.682 → 0.731 (+0.050 [+0.032, +0.066]) |
| … of those, in COCONUT or a biological source | 706 | 89.7 % → 95.8 % | 0.545 → 0.570 (+0.025 [+0.016, +0.036]) | 0.516 → 0.541 (+0.024 [+0.014, +0.035]) | 0.759 → 0.805 (+0.046 [+0.029, +0.065]) | 0.594 → 0.645 (+0.051 [+0.033, +0.070]) | 0.564 → 0.618 (+0.054 [+0.035, +0.073]) | 0.728 → 0.782 (+0.054 [+0.035, +0.073]) |
| … of those, in PubChem only | 242 | 89.3 % → 93.4 % | 0.006 → 0.006 (-0.000 [-0.001, +0.001]) | 0.006 → 0.006 (-0.000 [-0.001, +0.001]) | 0.461 → 0.500 (+0.039 [+0.010, +0.072]) | 0.192 → 0.190 (-0.002 [-0.013, +0.009]) | 0.183 → 0.181 (-0.002 [-0.013, +0.009]) | 0.545 → 0.582 (+0.037 [+0.006, +0.069]) |
| **legacy tier 1, all** (with 1,010 GNPS uploads in no database, misses by definition) | 2,146 | 86.4 % → 91.0 % | 0.246 → 0.254 (+0.009 [+0.005, +0.012]) | 0.226 → 0.234 (+0.008 [+0.005, +0.012]) | 0.376 → 0.396 (+0.020 [+0.013, +0.027]) | 0.267 → 0.286 (+0.019 [+0.012, +0.026]) | 0.250 → 0.270 (+0.020 [+0.013, +0.026]) | 0.372 → 0.395 (+0.022 [+0.015, +0.030]) |
| **legacy tier 2, all**: public-library molecules, other instruments | 3,172 | 92.2 % → 96.6 % | 0.415 → 0.432 (+0.017 [+0.013, +0.022]) | 0.390 → 0.407 (+0.017 [+0.013, +0.021]) | 0.794 → 0.830 (+0.036 [+0.029, +0.044]) | 0.551 → 0.581 (+0.030 [+0.025, +0.036]) | 0.512 → 0.541 (+0.029 [+0.024, +0.035]) | 0.810 → 0.848 (+0.037 [+0.030, +0.044]) |

Every molecule of a set counts in every column (a molecule left without a reference spectrum under "with public spectra" is read by its score), so the last
column of each tier is lower than the recall page's, which reads only the molecules that still have a reference.

**The decision reading** on the external check, made once, after the rule below was written ([`refit_share_external.json`](refit_share_external.json)). The cut by share with the weights fitted on its lists, against the evaluation run's own
outputs (the fixed cut, the shipped weights). "Twins hidden" is the board-like condition of [the evaluation page](../evaluation/pipeline_readings.md).

| dataset | molecules | candidates per molecule (mean) | tier 0: library off | twins hidden | tier 1: library off | twins hidden |
|---|---:|---|---|---|---|---|
| CASMI 2022 transfer | 468 | 4,268 → 3,678 | 0.179 → 0.192 (+0.013 [+0.002, +0.024]) | 0.215 → 0.233 (+0.018 [+0.004, +0.033]) | 0.278 → 0.293 (+0.014 [+0.000, +0.029]) | 0.302 → 0.314 (+0.012 [-0.003, +0.027]) |
| CASMI 2022 transfer, the molecules the ranker never saw | 396 |  | 0.129 → 0.129 (+0.001 [-0.006, +0.008]) | 0.136 → 0.137 (+0.001 [-0.005, +0.009]) | 0.233 → 0.228 (-0.006 [-0.015, +0.004]) | 0.239 → 0.232 (-0.006 [-0.015, +0.003]) |
| CASMI 2017 | 164 | 5,167 → 4,540 | 0.245 → 0.253 (+0.008 [+0.000, +0.021]) | 0.599 → 0.617 (+0.019 [+0.001, +0.039]) | 0.418 → 0.446 (+0.028 [+0.011, +0.050]) | 0.624 → 0.645 (+0.022 [+0.004, +0.043]) |
| CASMI 2017, the molecules the ranker never saw | 49 |  | 0.191 → 0.191 (+0.000 [+0.000, +0.000]) | 0.429 → 0.429 (+0.000 [+0.000, +0.000]) | 0.298 → 0.311 (+0.013 [+0.001, +0.035]) | 0.476 → 0.480 (+0.004 [-0.000, +0.013]) |

> Written before the reading. The cut by share becomes the isomer stage's default if, with the weights fitted on its lists: (1) no dev set's reading (refit_share.json) is lower with a 95 % interval below zero; (2) on CASMI 2022, with the twins hidden, neither tier's MRR@25 is lower with a 95 % interval below zero. A gain is not required on CASMI 2022: its fixed cut already hands on the answer's formula for 95.9 % of the molecules, so the cut has little to add there, and it hands on fewer candidates.

- **By the rule the cut by share qualifies**: no dev reading is lower with an interval below zero, and on CASMI 2022 with the twins hidden tier 0 is higher
  and tier 1 is not lower.
- **Where the gain is.** On the dev tiers, whose fixed cut loses 8 to 14 % of the answers, it is +0.02 to +0.05 under tier 1. On CASMI 2022 the fixed cut
  already hands on the answer's formula for 95.9 %, and the gain there comes from the molecules that have reference spectra or that the ranker was trained on.
  On the 396 it never saw the reading is flat under tier 0 and 0.006 lower under tier 1, inside its interval. The cut hands on a seventh fewer candidates there.
- **What the test does not separate**: the cut from the refitted weights. The comparison is the one a switch of the default would make, both together.

## The change of the default on the evaluation datasets

Since 12 November 2026 the cut by share is the isomer stage's default and the weights fitted on its lists are the ranking stage's. This is that change read on the six
evaluation datasets: the pipeline before it (the fixed cut of 20 with its weights: the evaluation run's own outputs) → the pipeline after it. MRR@25 over every
molecule read, the difference paired by molecule with its 95 % interval ([`refit_share_folds.json`](refit_share_folds.json) for the four datasets with folds, their
molecules of folds 0 to 4; [`refit_share_external.json`](refit_share_external.json) for the two CASMI datasets, the external check, read once).

- **Library off**: the score alone. **Twins hidden**: the library rule on, the query's own library copies hidden, and a molecule whose structure only the spectral
  libraries hold counted as a miss: the board-like condition of [the evaluation page](../evaluation/pipeline_readings.md).
- **Tier 0** is the ranking stage without the ranker (its default); **tier 1** adds the archived ranker's cosine.
- **The molecules the ranker never saw** are the rows to read for tier 1 on Public natural products and GNPS timsTOF stress: the ranker was trained on most of the others.

| dataset | molecules | answer among the candidates | candidates per molecule (mean) | tier 0: library off | tier 0: twins hidden | tier 1: library off | tier 1: twins hidden |
|---|---:|---|---|---|---|---|---|
| Enveda natural products | 168 | 98.2 % → 98.8 % | 5,484 → 4,626 | 0.752 → 0.754 (+0.002 [+0.000, +0.006]) | 0.828 → 0.834 (+0.006 [+0.000, +0.024]) | 0.567 → 0.588 (+0.021 [+0.009, +0.036]) | 0.788 → 0.796 (+0.008 [+0.000, +0.022]) |
| TIMS Bench plant standards | 17 | 100.0 % → 100.0 % | 8,073 → 6,672 | 0.760 → 0.760 (+0.000 [+0.000, +0.000]) | 0.912 → 0.912 (+0.000 [+0.000, +0.000]) | 0.564 → 0.579 (+0.015 [+0.000, +0.039]) | 0.824 → 0.824 (+0.000 [+0.000, +0.000]) |
| Public natural products | 3,226 | 92.9 % → 98.2 % | 4,159 → 4,050 | 0.346 → 0.359 (+0.013 [+0.010, +0.016]) | 0.496 → 0.516 (+0.020 [+0.016, +0.025]) | 0.568 → 0.606 (+0.038 [+0.032, +0.045]) | 0.641 → 0.678 (+0.037 [+0.031, +0.043]) |
| Public natural products, the molecules the ranker never saw | 844 |  |  | 0.422 → 0.431 (+0.009 [+0.005, +0.015]) | 0.576 → 0.593 (+0.017 [+0.008, +0.026]) | 0.417 → 0.438 (+0.021 [+0.014, +0.029]) | 0.577 → 0.599 (+0.022 [+0.013, +0.032]) |
| GNPS timsTOF stress | 8,012 | 78.9 % → 91.1 % | 6,015 → 6,061 | 0.296 → 0.327 (+0.031 [+0.028, +0.035]) | 0.492 → 0.587 (+0.095 [+0.089, +0.102]) | not run | not run |
| GNPS timsTOF stress, the molecules the ranker never saw | 2,341 |  |  | 0.266 → 0.284 (+0.019 [+0.014, +0.024]) | 0.393 → 0.429 (+0.036 [+0.028, +0.044]) | not run | not run |
| CASMI 2022 transfer | 468 |  | 4,268 → 3,678 | 0.179 → 0.192 (+0.013 [+0.002, +0.024]) | 0.215 → 0.233 (+0.018 [+0.004, +0.033]) | 0.278 → 0.293 (+0.014 [+0.000, +0.029]) | 0.302 → 0.314 (+0.012 [-0.003, +0.027]) |
| CASMI 2022 transfer, the molecules the ranker never saw | 396 |  |  | 0.129 → 0.129 (+0.001 [-0.006, +0.008]) | 0.136 → 0.137 (+0.001 [-0.005, +0.009]) | 0.233 → 0.228 (-0.006 [-0.015, +0.004]) | 0.239 → 0.232 (-0.006 [-0.015, +0.003]) |
| CASMI 2017 | 164 |  | 5,167 → 4,540 | 0.245 → 0.253 (+0.008 [+0.000, +0.021]) | 0.599 → 0.617 (+0.019 [+0.001, +0.039]) | 0.418 → 0.446 (+0.028 [+0.011, +0.050]) | 0.624 → 0.645 (+0.022 [+0.004, +0.043]) |
| CASMI 2017, the molecules the ranker never saw | 49 |  |  | 0.191 → 0.191 (+0.000 [+0.000, +0.000]) | 0.429 → 0.429 (+0.000 [+0.000, +0.000]) | 0.298 → 0.311 (+0.013 [+0.001, +0.035]) | 0.476 → 0.480 (+0.004 [-0.000, +0.013]) |

For the two CASMI datasets the answer's formula is handed on for 95.9 → 98.3 % (CASMI 2022 transfer) and 97.6 → 99.4 % (CASMI 2017): "The external check", above.
No dataset reads lower with an interval below zero. The gain is largest where the fixed cut lost the most answers, on GNPS timsTOF stress and Public natural
products. On Enveda natural products and TIMS Bench plant standards tier 0 is the same within a molecule, with a sixth fewer candidates, and tier 1 gains
0.02 with the library off: the formula's weight is higher in the weights fitted on the new lists. On CASMI 2022 transfer the gain is on the molecules with
reference spectra or in the ranker's training set; its 396 molecules the ranker never saw read the same under tier 0 and 0.006 lower under tier 1, inside the interval.
Tier 1 on GNPS timsTOF stress was not run for this table; [the evaluation page](../evaluation/pipeline_readings.md), the current pipeline's standing reading on the
six datasets, has it.

## Reproduce

```sh
.venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py fit      # folds 0-4
.venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py check    # the external check: once per finished candidate
.venv/bin/python -I pipeline/results/formula_to_isomer/scripts/cut_through_ranking.py    # the cut by share through the ranking stage (tier 1: about 15 minutes without GNPS)
.venv/bin/python -I pipeline/results/formula_to_isomer/scripts/refit_on_share.py prepare|tier0|caches|tier1|compare|external --source <the fixed cut's build tree>
                                                                                         # the refit test: in a checkout of its own (the script's docstring)
.venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py render
```

It needs the evaluation build (`build/evaluation/`), the evaluation runs (`build/evaluation_runs/`) and the index; `--evaluation`, `--runs` and `--index` name them elsewhere.
