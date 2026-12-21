# The weakness map: where the pipeline loses score

*Written by [`pipeline/evaluation/weakness_map.py`](../../evaluation/weakness_map.py) from the frozen baseline `wave_d_s4_t1a` of the dev04 feature cube (built 2026-12-01T06:19:28Z; per-molecule table SHA-256 `88f7de73fcb5…`). Do not edit this page by hand: run the script again when the current best model or the cube changes. The record is [`weakness_map.json`](weakness_map.json).*

## How to read it

- **The molecules:** development folds 0 to 4 only. No CASMI set is read.
- **Score:** MRR@25 with the library on and the answer's own reference spectra hidden (`noref`), the closest local reading to a new molecule.
- **Share of lost score:** a molecule loses 1 minus its reciprocal rank. The share says how much of the pool's whole loss a slice holds.
- **Library cost:** the score with the library on (`noref`) minus the score with the library off (`nolib`), molecule by molecule. A negative number is the cost of wrong promotions.
- **CHO and CHNO:** the answer holds carbon, hydrogen and oxygen only; or those and nitrogen. "other" holds sulfur, phosphorus or a halogen.
- A slice with fewer than 10 molecules is left out of the tables. The record holds it.

## The finding

On the natural-product folds (1,029 molecules of Enveda natural products, TIMS Bench plant standards and Public natural products), CHO molecules score 0.632 and CHNO molecules score 0.869. CHO molecules are 70% of the pool and hold 86% of its lost score. For 26% of them the answer is at place 2 or 3, and those near misses hold 40% of the CHO loss; answers at places 4 to 25 hold 40% and answers outside the 25 hold 20%.

## Natural-product folds

| Element class | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| CHO | 717 (70%) | 0.632 | 0.604 to 0.661 | 86% | 49% | 26% | 17% | 8% | -0.059 |
| CHNO | 277 (27%) | 0.869 | 0.836 to 0.901 | 12% | 80% | 13% | 3% | 4% | -0.035 |
| other | 35 (3%) | 0.821 | 0.707 to 0.929 | 2% | 74% | 14% | 3% | 9% | +0.000 |

| Element class and mass half | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| CHO, light (348 Da or less) | 335 (33%) | 0.601 | 0.559 to 0.642 | 44% | 44% | 29% | 18% | 9% | -0.054 |
| CHO, heavy (over 348 Da) | 382 (37%) | 0.660 | 0.623 to 0.698 | 42% | 52% | 25% | 17% | 7% | -0.063 |
| CHNO, light (348 Da or less) | 156 (15%) | 0.840 | 0.792 to 0.885 | 8% | 76% | 17% | 3% | 4% | -0.037 |
| CHNO, heavy (over 348 Da) | 121 (12%) | 0.907 | 0.862 to 0.947 | 4% | 86% | 9% | 2% | 2% | -0.033 |
| other, heavy (over 348 Da) | 20 (2%) | 0.738 | 0.575 to 0.875 | 2% | 60% | 25% | 5% | 10% | +0.000 |
| other, light (348 Da or less) | 15 (1%) | 0.933 | 0.800 to 1.000 | 0% | 93% | 0% | 0% | 7% | +0.000 |

| Mass band | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| up to 200 Da | 71 (7%) | 0.670 | 0.582 to 0.755 | 8% | 54% | 24% | 14% | 8% | -0.066 |
| 200 to 250 Da | 94 (9%) | 0.686 | 0.606 to 0.765 | 10% | 60% | 15% | 18% | 7% | -0.020 |
| 250 to 300 Da | 187 (18%) | 0.664 | 0.608 to 0.718 | 21% | 53% | 26% | 12% | 10% | -0.061 |
| 300 to 348 Da | 154 (15%) | 0.714 | 0.658 to 0.769 | 14% | 57% | 28% | 11% | 4% | -0.040 |
| 348 to 450 Da | 259 (25%) | 0.723 | 0.677 to 0.766 | 23% | 61% | 19% | 13% | 7% | -0.047 |
| 450 to 600 Da | 151 (15%) | 0.709 | 0.649 to 0.767 | 14% | 59% | 22% | 14% | 5% | -0.047 |
| over 600 Da | 113 (11%) | 0.729 | 0.663 to 0.791 | 10% | 60% | 24% | 12% | 4% | -0.078 |

The next table counts the known structures of the answer's formula in the isomer index: the true crowding.

| Known isomers of the answer's formula | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| up to 100 | 194 (19%) | 0.812 | 0.770 to 0.853 | 12% | 70% | 22% | 7% | 1% | -0.044 |
| 101 to 300 | 143 (14%) | 0.674 | 0.615 to 0.732 | 15% | 52% | 27% | 19% | 2% | -0.089 |
| 301 to 1,000 | 211 (21%) | 0.726 | 0.676 to 0.775 | 19% | 62% | 18% | 15% | 5% | -0.034 |
| 1,001 to 3,000 | 255 (25%) | 0.649 | 0.604 to 0.695 | 29% | 50% | 28% | 15% | 7% | -0.068 |
| over 3,000 | 208 (20%) | 0.722 | 0.671 to 0.773 | 19% | 62% | 19% | 11% | 8% | -0.031 |
| answer not among the candidates | 18 (2%) | 0.000 | 0.000 to 0.000 | 6% | 0% | 0% | 0% | 100% | +0.000 |

The table after it counts only the candidates the cube kept (about 116 for each molecule) that share the answer's formula. That count stops near 100, so it cannot tell a formula with 150 isomers from one with 10,000.

| Kept candidates with the answer's formula | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 to 20 | 57 (6%) | 0.886 | 0.820 to 0.943 | 2% | 81% | 14% | 5% | 0% | -0.018 |
| 21 to 50 | 82 (8%) | 0.817 | 0.748 to 0.881 | 5% | 72% | 17% | 9% | 2% | -0.021 |
| 51 to 100 | 320 (31%) | 0.759 | 0.721 to 0.795 | 25% | 64% | 22% | 12% | 2% | -0.041 |
| over 100 | 552 (54%) | 0.657 | 0.625 to 0.688 | 62% | 52% | 25% | 16% | 7% | -0.066 |
| answer not among the candidates | 18 (2%) | 0.000 | 0.000 to 0.000 | 6% | 0% | 0% | 0% | 100% | +0.000 |

| Polarity of the spectra | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| both | 511 (50%) | 0.699 | 0.667 to 0.729 | 50% | 55% | 28% | 12% | 5% | -0.063 |
| pos_only | 294 (29%) | 0.754 | 0.712 to 0.794 | 24% | 66% | 16% | 11% | 6% | -0.037 |
| neg_only | 209 (20%) | 0.660 | 0.607 to 0.713 | 23% | 54% | 20% | 16% | 10% | -0.044 |
| other | 15 (1%) | 0.426 | 0.220 to 0.643 | 3% | 33% | 7% | 40% | 20% | +0.000 |

| Adduct family | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| pos_mh | 690 (67%) | 0.725 | 0.699 to 0.752 | 62% | 60% | 24% | 11% | 5% | -0.060 |
| neg_mh | 274 (27%) | 0.668 | 0.622 to 0.713 | 30% | 54% | 23% | 15% | 8% | -0.037 |
| pos_other | 40 (4%) | 0.716 | 0.595 to 0.829 | 4% | 62% | 12% | 22% | 2% | -0.026 |
| pos_na_k | 15 (1%) | 0.426 | 0.220 to 0.643 | 3% | 33% | 7% | 40% | 20% | +0.000 |
| neg_other | 10 (1%) | 0.435 | 0.145 to 0.725 | 2% | 40% | 0% | 20% | 40% | +0.000 |

| Spectra for the molecule | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 spectrum | 180 (17%) | 0.669 | 0.610 to 0.727 | 19% | 57% | 18% | 12% | 13% | -0.038 |
| 2 spectra | 112 (11%) | 0.728 | 0.654 to 0.797 | 10% | 63% | 15% | 14% | 7% | -0.041 |
| 3 or more spectra | 737 (72%) | 0.707 | 0.680 to 0.732 | 71% | 57% | 25% | 13% | 5% | -0.055 |

| Dataset | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| public_natural_products | 844 (82%) | 0.672 | 0.646 to 0.697 | 90% | 54% | 23% | 15% | 7% | -0.049 |
| enveda_natural_products | 168 (16%) | 0.835 | 0.790 to 0.878 | 9% | 74% | 19% | 5% | 2% | -0.060 |
| timsbench_plant_standards | 17 (2%) | 0.912 | 0.824 to 1.000 | 0% | 82% | 18% | 0% | 0% | -0.029 |

## Is the CHO gap an effect of mass or of crowding?

CHO molecules are heavier than CHNO molecules: the median mass is 356 Da against 312 Da, and 47% against 56% are at 348 Da or less. Their formulas are less crowded: the median number of known isomers is 719 against 2,239. The table compares the two classes inside cells of equal mass half and equal crowding; a cell needs 10 molecules of each class. CHO scores lower in 7 of the 7 cells (the gaps run from -0.19 to -0.39), and the interval lies below zero in 7. So neither mass nor crowding explains the gap.

| Mass half | Known isomers of the answer's formula | CHO molecules | CHO score | CHNO molecules | CHNO score | Gap | 95% interval |
|---|---|---:|---:|---:|---:|---:|---|
| heavy (over 348 Da) | up to 100 | 119 | 0.731 | 45 | 0.963 | -0.232 | -0.302 to -0.159 |
| heavy (over 348 Da) | 101 to 300 | 97 | 0.633 | 16 | 0.950 | -0.317 | -0.419 to -0.183 |
| heavy (over 348 Da) | 301 to 1,000 | 104 | 0.669 | 25 | 0.896 | -0.227 | -0.346 to -0.104 |
| heavy (over 348 Da) | 1,001 to 3,000 | 55 | 0.622 | 10 | 0.850 | -0.228 | -0.400 to -0.048 |
| light (348 Da or less) | 301 to 1,000 | 66 | 0.685 | 12 | 1.000 | -0.315 | -0.405 to -0.228 |
| light (348 Da or less) | 1,001 to 3,000 | 161 | 0.616 | 28 | 0.809 | -0.192 | -0.316 to -0.059 |
| light (348 Da or less) | over 3,000 | 78 | 0.467 | 104 | 0.859 | -0.392 | -0.492 to -0.290 |

## Does the CHO gap repeat?

Yes, in each development dataset. The datasets come from separate sources of spectra. TIMS Bench plant standards has 17 molecules, so read its row as a direction only.

| Dataset | Molecules | CHO share | CHO score | CHNO score | Gap | 95% interval |
|---|---:|---:|---:|---:|---:|---|
| enveda_natural_products | 168 | 52% | 0.776 | 0.932 | -0.157 | -0.237 to -0.076 |
| gnps_timstof_stress | 2,341 | 38% | 0.435 | 0.701 | -0.266 | -0.302 to -0.228 |
| public_natural_products | 844 | 73% | 0.608 | 0.844 | -0.236 | -0.286 to -0.183 |
| timsbench_plant_standards | 17 | 65% | 0.864 | 1.000 | -0.136 | -0.273 to 0.000 |

## GNPS timsTOF stress

A stress set with rough precursors and many synthetic products. Read it for the kind of spectrum that fails, not for the test's chemistry.

| Element class | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| CHO | 888 (38%) | 0.435 | 0.408 to 0.463 | 56% | 32% | 20% | 21% | 28% | -0.039 |
| CHNO | 976 (42%) | 0.701 | 0.676 to 0.726 | 33% | 62% | 15% | 10% | 13% | -0.018 |
| other | 477 (20%) | 0.797 | 0.764 to 0.829 | 11% | 74% | 11% | 4% | 11% | -0.014 |

| Spectra for the molecule | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 spectrum | 1,183 (51%) | 0.468 | 0.444 to 0.493 | 71% | 37% | 16% | 17% | 30% | -0.020 |
| 2 spectra | 297 (13%) | 0.642 | 0.598 to 0.687 | 12% | 52% | 25% | 12% | 11% | -0.027 |
| 3 or more spectra | 861 (37%) | 0.820 | 0.798 to 0.842 | 17% | 74% | 14% | 8% | 4% | -0.031 |

| Mass band | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| up to 200 Da | 25 (1%) | 0.267 | 0.150 to 0.400 | 2% | 12% | 24% | 32% | 32% | -0.022 |
| 200 to 250 Da | 48 (2%) | 0.319 | 0.197 to 0.443 | 4% | 27% | 8% | 8% | 56% | +0.000 |
| 250 to 300 Da | 240 (10%) | 0.647 | 0.593 to 0.700 | 10% | 56% | 15% | 11% | 18% | -0.013 |
| 300 to 348 Da | 300 (13%) | 0.682 | 0.634 to 0.729 | 11% | 61% | 11% | 10% | 18% | -0.020 |
| 348 to 450 Da | 650 (28%) | 0.726 | 0.696 to 0.757 | 20% | 66% | 12% | 7% | 15% | -0.020 |
| 450 to 600 Da | 971 (41%) | 0.545 | 0.519 to 0.572 | 50% | 43% | 20% | 19% | 18% | -0.034 |
| over 600 Da | 107 (5%) | 0.632 | 0.554 to 0.709 | 4% | 50% | 25% | 6% | 19% | -0.032 |

## The development folds beside the public board

The development folds hold known structures only. So they have few answers outside the 25 and many at places 2 to 25, and the board is the reverse. A local gain from a better order of places 2 to 25 is worth less on the board than it reads here.

| Where | Molecules | Score | Place 1 | Places 2–25 | Outside the 25 |
|---|---:|---:|---:|---:|---:|
| natural products noref | 1,029 | 0.703 | 58% | 36% | 7% |
| enveda natural products noref | 168 | 0.835 | 74% | 24% | 2% |
| natural products twins | 1,029 | 0.785 | 71% | 23% | 6% |
| enveda natural products twins | 168 | 0.929 | 90% | 8% | 2% |
| natural products nolib | 1,029 | 0.753 | 66% | 27% | 7% |
| enveda natural products nolib | 168 | 0.896 | 84% | 14% | 2% |
| public board | 125 | 0.482 | 43% | 15% | 41% |

## Can a board probe confirm the CHO gap?

Probably not. The board scores about 125 of the test's about 400 molecules. A subset probe keeps the real guesses of 40% of the test, all of them molecules the pipeline calls CHO, and writes fillers for the rest. Its chance to show the gap that the development folds predict, in a one-sided 5% test, is 14% to 33%.

| Gap predicted from | CHO score on the board | Other molecules' score | Predicted reading | Standard error | Expected z | Chance |
|---|---:|---:|---:|---:|---:|---:|
| enveda natural products | 0.448 | 0.519 | -0.057 | 0.101 | 0.57 | 14% |
| natural products | 0.410 | 0.560 | -0.121 | 0.099 | 1.21 | 33% |

The reading is the kept molecules' mean score minus the other molecules' mean score. The board score of the unchanged pipeline is known, so one probe reads both groups. The pipeline's own call of CHO has errors that this sum leaves out, so the true chance is lower.

The noise model is the one the probes' records use: the test's molecules are fixed, and the board scores a random part of them. Three assumptions stand behind the predicted gap, and each could fail:

- 52% of the test is CHO, as in Enveda natural products.
- The ratio of the CHO score to the other molecules' score on the board is the ratio on a development set.
- Answers that are in no database are as common among CHO molecules as among the others.
