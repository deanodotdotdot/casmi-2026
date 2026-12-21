# The weakness map: where the pipeline loses score

*Written by [`pipeline/evaluation/weakness_map.py`](../../evaluation/weakness_map.py) from the frozen baseline `wave_d_s4_t1a_v2_t1c` of the dev04 feature cube (built 2026-12-01T06:19:28Z; per-molecule table SHA-256 `ce8a04b284f2…`). Do not edit this page by hand: run the script again when the current best model or the cube changes. The record is [`weakness_map.json`](weakness_map.json).*

## How to read it

- **The molecules:** development folds 0 to 4 only. No CASMI set is read.
- **Score:** MRR@25 with the library on and the answer's own reference spectra hidden (`noref`), the closest local reading to a new molecule.
- **Share of lost score:** a molecule loses 1 minus its reciprocal rank. The share says how much of the pool's whole loss a slice holds.
- **Library cost:** the score with the library on (`noref`) minus the score with the library off (`nolib`), molecule by molecule. A negative number is the cost of wrong promotions.
- **CHO and CHNO:** the answer holds carbon, hydrogen and oxygen only; or those and nitrogen. "other" holds sulfur, phosphorus or a halogen.
- A slice with fewer than 10 molecules is left out of the tables. The record holds it.

## The finding

On the natural-product folds (1,029 molecules of Enveda natural products, TIMS Bench plant standards and Public natural products), CHO molecules score 0.650 and CHNO molecules score 0.882. CHO molecules are 70% of the pool and hold 87% of its lost score. For 25% of them the answer is at place 2 or 3, and those near misses hold 40% of the CHO loss; answers at places 4 to 25 hold 39% and answers outside the 25 hold 21%.

## Natural-product folds

| Element class | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| CHO | 717 (70%) | 0.650 | 0.622 to 0.678 | 87% | 51% | 25% | 16% | 8% | -0.045 |
| CHNO | 277 (27%) | 0.882 | 0.850 to 0.913 | 11% | 83% | 11% | 3% | 4% | -0.023 |
| other | 35 (3%) | 0.821 | 0.707 to 0.929 | 2% | 74% | 14% | 3% | 9% | +0.000 |

| Element class and mass half | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| CHO, light (348 Da or less) | 335 (33%) | 0.623 | 0.581 to 0.664 | 44% | 48% | 27% | 17% | 9% | -0.035 |
| CHO, heavy (over 348 Da) | 382 (37%) | 0.673 | 0.636 to 0.710 | 43% | 54% | 24% | 16% | 7% | -0.054 |
| CHNO, light (348 Da or less) | 156 (15%) | 0.863 | 0.817 to 0.907 | 7% | 80% | 12% | 3% | 4% | -0.015 |
| CHNO, heavy (over 348 Da) | 121 (12%) | 0.907 | 0.862 to 0.947 | 4% | 86% | 9% | 2% | 2% | -0.033 |
| other, heavy (over 348 Da) | 20 (2%) | 0.738 | 0.575 to 0.875 | 2% | 60% | 25% | 5% | 10% | +0.000 |
| other, light (348 Da or less) | 15 (1%) | 0.933 | 0.800 to 1.000 | 0% | 93% | 0% | 0% | 7% | +0.000 |

| Mass band | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| up to 200 Da | 71 (7%) | 0.713 | 0.624 to 0.798 | 7% | 61% | 20% | 11% | 8% | -0.033 |
| 200 to 250 Da | 94 (9%) | 0.692 | 0.612 to 0.771 | 10% | 61% | 15% | 17% | 7% | -0.006 |
| 250 to 300 Da | 187 (18%) | 0.685 | 0.629 to 0.739 | 20% | 57% | 22% | 12% | 10% | -0.039 |
| 300 to 348 Da | 154 (15%) | 0.737 | 0.681 to 0.791 | 14% | 60% | 25% | 10% | 4% | -0.026 |
| 348 to 450 Da | 259 (25%) | 0.737 | 0.692 to 0.781 | 24% | 63% | 17% | 12% | 7% | -0.037 |
| 450 to 600 Da | 151 (15%) | 0.717 | 0.658 to 0.775 | 15% | 60% | 23% | 13% | 5% | -0.042 |
| over 600 Da | 113 (11%) | 0.731 | 0.665 to 0.793 | 10% | 60% | 25% | 12% | 4% | -0.076 |

The next table counts the known structures of the answer's formula in the isomer index: the true crowding.

| Known isomers of the answer's formula | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| up to 100 | 194 (19%) | 0.813 | 0.771 to 0.854 | 12% | 70% | 22% | 7% | 1% | -0.043 |
| 101 to 300 | 143 (14%) | 0.696 | 0.637 to 0.752 | 15% | 55% | 27% | 17% | 2% | -0.071 |
| 301 to 1,000 | 211 (21%) | 0.744 | 0.694 to 0.792 | 19% | 65% | 17% | 14% | 5% | -0.018 |
| 1,001 to 3,000 | 255 (25%) | 0.673 | 0.627 to 0.719 | 29% | 54% | 24% | 15% | 7% | -0.049 |
| over 3,000 | 208 (20%) | 0.736 | 0.686 to 0.787 | 19% | 64% | 18% | 10% | 8% | -0.020 |
| answer not among the candidates | 18 (2%) | 0.000 | 0.000 to 0.000 | 6% | 0% | 0% | 0% | 100% | +0.000 |

The table after it counts only the candidates the cube kept (about 116 for each molecule) that share the answer's formula. That count stops near 100, so it cannot tell a formula with 150 isomers from one with 10,000.

| Kept candidates with the answer's formula | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 to 20 | 57 (6%) | 0.886 | 0.820 to 0.943 | 2% | 81% | 14% | 5% | 0% | -0.018 |
| 21 to 50 | 82 (8%) | 0.817 | 0.748 to 0.881 | 5% | 72% | 17% | 9% | 2% | -0.021 |
| 51 to 100 | 320 (31%) | 0.771 | 0.734 to 0.808 | 25% | 67% | 20% | 12% | 2% | -0.031 |
| over 100 | 552 (54%) | 0.678 | 0.647 to 0.710 | 61% | 55% | 23% | 14% | 7% | -0.047 |
| answer not among the candidates | 18 (2%) | 0.000 | 0.000 to 0.000 | 6% | 0% | 0% | 0% | 100% | +0.000 |

| Polarity of the spectra | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| both | 511 (50%) | 0.717 | 0.685 to 0.747 | 50% | 58% | 26% | 11% | 5% | -0.048 |
| pos_only | 294 (29%) | 0.761 | 0.719 to 0.802 | 24% | 68% | 15% | 11% | 6% | -0.028 |
| neg_only | 209 (20%) | 0.682 | 0.628 to 0.736 | 23% | 58% | 17% | 15% | 10% | -0.029 |
| other | 15 (1%) | 0.426 | 0.220 to 0.643 | 3% | 33% | 7% | 40% | 20% | +0.000 |

| Adduct family | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| pos_mh | 690 (67%) | 0.742 | 0.715 to 0.768 | 62% | 62% | 22% | 10% | 5% | -0.045 |
| neg_mh | 274 (27%) | 0.686 | 0.640 to 0.731 | 30% | 57% | 20% | 14% | 8% | -0.025 |
| pos_other | 40 (4%) | 0.717 | 0.595 to 0.830 | 4% | 62% | 12% | 22% | 2% | -0.025 |
| pos_na_k | 15 (1%) | 0.426 | 0.220 to 0.643 | 3% | 33% | 7% | 40% | 20% | +0.000 |
| neg_other | 10 (1%) | 0.435 | 0.145 to 0.725 | 2% | 40% | 0% | 20% | 40% | +0.000 |

| Spectra for the molecule | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 spectrum | 180 (17%) | 0.690 | 0.630 to 0.748 | 19% | 61% | 15% | 12% | 13% | -0.025 |
| 2 spectra | 112 (11%) | 0.742 | 0.668 to 0.812 | 10% | 66% | 13% | 13% | 7% | -0.032 |
| 3 or more spectra | 737 (72%) | 0.721 | 0.695 to 0.747 | 71% | 59% | 23% | 12% | 5% | -0.042 |

| Dataset | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| public_natural_products | 844 (82%) | 0.686 | 0.660 to 0.712 | 91% | 56% | 22% | 14% | 7% | -0.038 |
| enveda_natural_products | 168 (16%) | 0.859 | 0.816 to 0.900 | 8% | 78% | 15% | 4% | 2% | -0.039 |
| timsbench_plant_standards | 17 (2%) | 0.912 | 0.824 to 1.000 | 1% | 82% | 18% | 0% | 0% | -0.029 |

## Is the CHO gap an effect of mass or of crowding?

CHO molecules are heavier than CHNO molecules: the median mass is 356 Da against 312 Da, and 47% against 56% are at 348 Da or less. Their formulas are less crowded: the median number of known isomers is 719 against 2,239. The table compares the two classes inside cells of equal mass half and equal crowding; a cell needs 10 molecules of each class. CHO scores lower in 7 of the 7 cells (the gaps run from -0.20 to -0.40), and the interval lies below zero in 7. So neither mass nor crowding explains the gap.

| Mass half | Known isomers of the answer's formula | CHO molecules | CHO score | CHNO molecules | CHNO score | Gap | 95% interval |
|---|---|---:|---:|---:|---:|---:|---|
| heavy (over 348 Da) | up to 100 | 119 | 0.733 | 45 | 0.963 | -0.230 | -0.301 to -0.158 |
| heavy (over 348 Da) | 101 to 300 | 97 | 0.654 | 16 | 0.950 | -0.296 | -0.397 to -0.163 |
| heavy (over 348 Da) | 301 to 1,000 | 104 | 0.681 | 25 | 0.896 | -0.215 | -0.334 to -0.091 |
| heavy (over 348 Da) | 1,001 to 3,000 | 55 | 0.649 | 10 | 0.850 | -0.201 | -0.372 to -0.020 |
| light (348 Da or less) | 301 to 1,000 | 66 | 0.723 | 12 | 1.000 | -0.277 | -0.367 to -0.191 |
| light (348 Da or less) | 1,001 to 3,000 | 161 | 0.637 | 28 | 0.850 | -0.213 | -0.327 to -0.086 |
| light (348 Da or less) | over 3,000 | 78 | 0.480 | 104 | 0.878 | -0.398 | -0.498 to -0.298 |

## Does the CHO gap repeat?

Yes, in each development dataset. The datasets come from separate sources of spectra. TIMS Bench plant standards has 17 molecules, so read its row as a direction only.

| Dataset | Molecules | CHO share | CHO score | CHNO score | Gap | 95% interval |
|---|---:|---:|---:|---:|---:|---|
| enveda_natural_products | 168 | 52% | 0.799 | 0.961 | -0.163 | -0.237 to -0.089 |
| gnps_timstof_stress | 2,341 | 38% | 0.441 | 0.704 | -0.263 | -0.300 to -0.226 |
| public_natural_products | 844 | 73% | 0.625 | 0.852 | -0.227 | -0.277 to -0.176 |
| timsbench_plant_standards | 17 | 65% | 0.864 | 1.000 | -0.136 | -0.273 to 0.000 |

## GNPS timsTOF stress

A stress set with rough precursors and many synthetic products. Read it for the kind of spectrum that fails, not for the test's chemistry.

| Element class | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| CHO | 888 (38%) | 0.441 | 0.414 to 0.469 | 56% | 32% | 20% | 20% | 28% | -0.038 |
| CHNO | 976 (42%) | 0.704 | 0.680 to 0.729 | 33% | 62% | 15% | 10% | 13% | -0.016 |
| other | 477 (20%) | 0.798 | 0.765 to 0.830 | 11% | 74% | 11% | 4% | 11% | -0.014 |

| Spectra for the molecule | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 spectrum | 1,183 (51%) | 0.471 | 0.446 to 0.496 | 71% | 38% | 16% | 16% | 30% | -0.020 |
| 2 spectra | 297 (13%) | 0.650 | 0.605 to 0.695 | 12% | 53% | 24% | 12% | 11% | -0.023 |
| 3 or more spectra | 861 (37%) | 0.824 | 0.802 to 0.845 | 17% | 75% | 14% | 7% | 4% | -0.030 |

| Mass band | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| up to 200 Da | 25 (1%) | 0.269 | 0.153 to 0.402 | 2% | 12% | 24% | 32% | 32% | -0.020 |
| 200 to 250 Da | 48 (2%) | 0.320 | 0.198 to 0.444 | 4% | 27% | 8% | 8% | 56% | +0.000 |
| 250 to 300 Da | 240 (10%) | 0.648 | 0.594 to 0.701 | 10% | 57% | 15% | 10% | 18% | -0.010 |
| 300 to 348 Da | 300 (13%) | 0.690 | 0.642 to 0.737 | 11% | 63% | 11% | 9% | 18% | -0.012 |
| 348 to 450 Da | 650 (28%) | 0.727 | 0.696 to 0.757 | 20% | 66% | 13% | 6% | 15% | -0.020 |
| 450 to 600 Da | 971 (41%) | 0.551 | 0.525 to 0.578 | 49% | 44% | 19% | 19% | 18% | -0.035 |
| over 600 Da | 107 (5%) | 0.632 | 0.555 to 0.708 | 4% | 50% | 25% | 6% | 19% | -0.028 |

## The development folds beside the public board

The development folds hold known structures only. So they have few answers outside the 25 and many at places 2 to 25, and the board is the reverse. A local gain from a better order of places 2 to 25 is worth less on the board than it reads here.

| Where | Molecules | Score | Place 1 | Places 2–25 | Outside the 25 |
|---|---:|---:|---:|---:|---:|
| natural products noref | 1,029 | 0.718 | 60% | 33% | 7% |
| enveda natural products noref | 168 | 0.859 | 78% | 20% | 2% |
| natural products twins | 1,029 | 0.786 | 71% | 23% | 6% |
| enveda natural products twins | 168 | 0.934 | 91% | 7% | 2% |
| natural products nolib | 1,029 | 0.756 | 67% | 27% | 7% |
| enveda natural products nolib | 168 | 0.898 | 85% | 13% | 2% |
| public board | 125 | 0.482 | 43% | 15% | 41% |

## Can a board probe confirm the CHO gap?

Probably not. The board scores about 125 of the test's about 400 molecules. A subset probe keeps the real guesses of 40% of the test, all of them molecules the pipeline calls CHO, and writes fillers for the rest. Its chance to show the gap that the development folds predict, in a one-sided 5% test, is 14% to 31%.

| Gap predicted from | CHO score on the board | Other molecules' score | Predicted reading | Standard error | Expected z | Chance |
|---|---:|---:|---:|---:|---:|---:|
| enveda natural products | 0.448 | 0.518 | -0.056 | 0.101 | 0.56 | 14% |
| natural products | 0.413 | 0.556 | -0.115 | 0.100 | 1.16 | 31% |

The reading is the kept molecules' mean score minus the other molecules' mean score. The board score of the unchanged pipeline is known, so one probe reads both groups. The pipeline's own call of CHO has errors that this sum leaves out, so the true chance is lower.

The noise model is the one the probes' records use: the test's molecules are fixed, and the board scores a random part of them. Three assumptions stand behind the predicted gap, and each could fail:

- 52% of the test is CHO, as in Enveda natural products.
- The ratio of the CHO score to the other molecules' score on the board is the ratio on a development set.
- Answers that are in no database are as common among CHO molecules as among the others.
