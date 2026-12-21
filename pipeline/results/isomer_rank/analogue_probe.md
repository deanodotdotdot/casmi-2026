# Analogue evidence, probed on the first 100 tier-2 candidates

2026-11-13. Written by [`scripts/analogue_probe.py`](scripts/analogue_probe.py) from [`analogue_probe.json`](analogue_probe.json); the script's docstring defines every term. The development molecules of the evaluation datasets (folds 0 to 4) that the ranker never saw, each molecule's own reference spectra hidden, its first 100 candidates under the tier-2 score (the `mrr` tier-1 weights and the fragment terms), library off.

| dataset | molecules | with analogues | answer among the 100 |
|---|---:|---:|---:|
| Enveda natural products | 168 | 168 | 166 |
| TIMS Bench plant standards | 17 | 17 | 17 |
| Public natural products | 843 | 835 | 780 |
| GNPS timsTOF stress | 2,330 | 2,250 | 1,909 |

## Does the term separate the answer from the isomers of its formula?

Within-formula AUC (0.5 is chance).

| dataset | molecules | tier-2 score | ana_p3 | ana_p3_g3 | ana_p1 | ana_max | archive_ap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 166 | 0.977 | 0.875 | 0.919 | 0.854 | 0.917 | 0.921 |
| TIMS Bench plant standards | 17 | 0.996 | 0.796 | 0.840 | 0.755 | 0.878 | 0.861 |
| Public natural products | 777 | 0.941 | 0.830 | 0.870 | 0.809 | 0.877 | 0.872 |
| GNPS timsTOF stress | 1,885 | 0.919 | 0.843 | 0.880 | 0.824 | 0.892 | 0.885 |
| the four, pooled | 2,845 | 0.929 | 0.841 | 0.879 | 0.821 | 0.889 | 0.883 |

## Does it move the answer up?

The tier-2 score plus the term, its weight fitted on the other four folds. MRR@25, library off, tier 2 → re-ranked (paired difference [95 %]; molecules up, down). An answer outside the 100 stays outside.

**ana_p3** (weights by fold: {'0': [12.8827], '1': [12.6742], '2': [12.6613], '3': [12.0437], '4': [12.2891]})

| dataset | every molecule | PubChem-only answer | no reference spectrum left |
|---|---|---|---|
| Enveda natural products | 0.870 → 0.875 (+0.005 [-0.002, +0.013]; 8 up, 6 down) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]; 0 up, 0 down) | – |
| TIMS Bench plant standards | 0.887 → 0.887 (+0.000 [-0.088, +0.088]; 1 up, 1 down) | – | – |
| Public natural products | 0.597 → 0.610 (+0.013 [+0.004, +0.023]; 139 up, 86 down) | – | 0.496 → 0.500 (+0.004 [-0.047, +0.057]; 5 up, 7 down) |
| GNPS timsTOF stress | 0.513 → 0.562 (+0.049 [+0.042, +0.057]; 500 up, 124 down) | 0.597 → 0.623 (+0.026 [+0.013, +0.039]; 80 up, 42 down) | 0.408 → 0.440 (+0.032 [+0.010, +0.056]; 30 up, 11 down) |
| the four, pooled | 0.554 → 0.592 (+0.038 [+0.032, +0.043]; 648 up, 217 down) | 0.598 → 0.624 (+0.026 [+0.013, +0.039]; 80 up, 42 down) | 0.425 → 0.452 (+0.027 [+0.007, +0.049]; 35 up, 18 down) |

**ana_p3_g3** (weights by fold: {'0': [8.1917], '1': [8.2585], '2': [8.2778], '3': [8.049], '4': [7.8941]})

| dataset | every molecule | PubChem-only answer | no reference spectrum left |
|---|---|---|---|
| Enveda natural products | 0.870 → 0.869 (-0.001 [-0.013, +0.011]; 7 up, 10 down) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]; 0 up, 0 down) | – |
| TIMS Bench plant standards | 0.887 → 0.892 (+0.005 [-0.083, +0.088]; 2 up, 1 down) | – | – |
| Public natural products | 0.597 → 0.614 (+0.017 [+0.007, +0.027]; 136 up, 79 down) | – | 0.496 → 0.490 (-0.006 [-0.019, +0.005]; 4 up, 4 down) |
| GNPS timsTOF stress | 0.513 → 0.575 (+0.062 [+0.055, +0.071]; 517 up, 85 down) | 0.597 → 0.632 (+0.035 [+0.022, +0.049]; 77 up, 27 down) | 0.408 → 0.457 (+0.048 [+0.021, +0.076]; 37 up, 6 down) |
| the four, pooled | 0.554 → 0.602 (+0.048 [+0.041, +0.054]; 662 up, 175 down) | 0.598 → 0.632 (+0.035 [+0.022, +0.049]; 77 up, 27 down) | 0.425 → 0.463 (+0.038 [+0.017, +0.060]; 41 up, 10 down) |

**ana_p1** (weights by fold: {'0': [12.534], '1': [12.1068], '2': [12.2671], '3': [11.5546], '4': [11.9519]})

| dataset | every molecule | PubChem-only answer | no reference spectrum left |
|---|---|---|---|
| Enveda natural products | 0.870 → 0.874 (+0.004 [-0.003, +0.011]; 7 up, 5 down) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]; 0 up, 0 down) | – |
| TIMS Bench plant standards | 0.887 → 0.914 (+0.026 [-0.009, +0.088]; 1 up, 1 down) | – | – |
| Public natural products | 0.597 → 0.606 (+0.008 [-0.000, +0.017]; 116 up, 84 down) | – | 0.496 → 0.471 (-0.025 [-0.063, +0.002]; 4 up, 6 down) |
| GNPS timsTOF stress | 0.513 → 0.555 (+0.042 [+0.035, +0.049]; 483 up, 130 down) | 0.597 → 0.611 (+0.014 [+0.003, +0.026]; 73 up, 47 down) | 0.408 → 0.435 (+0.026 [+0.003, +0.051]; 31 up, 13 down) |
| the four, pooled | 0.554 → 0.585 (+0.032 [+0.026, +0.037]; 607 up, 220 down) | 0.598 → 0.612 (+0.014 [+0.003, +0.026]; 73 up, 47 down) | 0.425 → 0.442 (+0.016 [-0.003, +0.037]; 35 up, 19 down) |

**ana_max** (weights by fold: {'0': [7.8044], '1': [7.7186], '2': [7.5749], '3': [7.4605], '4': [7.3827]})

| dataset | every molecule | PubChem-only answer | no reference spectrum left |
|---|---|---|---|
| Enveda natural products | 0.870 → 0.857 (-0.013 [-0.037, +0.010]; 9 up, 15 down) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]; 0 up, 0 down) | – |
| TIMS Bench plant standards | 0.887 → 0.941 (+0.054 [-0.059, +0.172]; 3 up, 1 down) | – | – |
| Public natural products | 0.597 → 0.623 (+0.025 [+0.012, +0.040]; 160 up, 93 down) | – | 0.496 → 0.527 (+0.031 [-0.005, +0.077]; 7 up, 3 down) |
| GNPS timsTOF stress | 0.513 → 0.569 (+0.056 [+0.048, +0.064]; 543 up, 108 down) | 0.597 → 0.652 (+0.055 [+0.039, +0.073]; 105 up, 35 down) | 0.408 → 0.456 (+0.048 [+0.020, +0.077]; 38 up, 9 down) |
| the four, pooled | 0.554 → 0.599 (+0.045 [+0.038, +0.051]; 715 up, 217 down) | 0.598 → 0.653 (+0.055 [+0.039, +0.073]; 105 up, 35 down) | 0.425 → 0.470 (+0.045 [+0.021, +0.069]; 45 up, 12 down) |

