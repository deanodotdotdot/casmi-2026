# Tier 1 against tier 0 on the dev sets

Written by `pipeline/results/isomer_rank/scripts/tier1_readings.py` from `tier1_readings.json`. Tier 0: the class prior, the literature counts and the formula score; tier 1 adds b times the archived contrastive ranker's cosine (adduct-weighted mean over the molecule's spectra). Every molecule is read with weights cross-fitted without its fold (the fit's sets) or fitted on every fit molecule (the others). MRR@25 over every molecule of the set; differences are paired by molecule, with 2,000 bootstrap resamples of the set's molecules. Tier 1 is read without its held-out slice. Nothing here was used to choose a number.

## Tier 1 beside tier 0

| set | reading | molecules | tier 0 | tier 1 | tier 1 − tier 0 | hit@1 | hit@25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 1. library off | 188 | 0.749 [0.697, 0.801] | 0.572 [0.517, 0.628] | -0.177 [-0.244, -0.109] | 63.8 → 42.5 % | 95.7 → 94.2 % |
| **tier 1, test-like** | 2. no public spectrum | 188 | 0.635 [0.583, 0.686] | 0.504 [0.453, 0.554] | -0.131 [-0.188, -0.074] | 46.3 → 31.9 % | 95.2 → 94.2 % |
| **tier 1, test-like** | 3. with public spectra | 188 | 0.847 [0.806, 0.890] | 0.811 [0.763, 0.858] | -0.037 [-0.072, -0.002] | 77.7 → 73.9 % | 97.3 → 95.7 % |
| tier 1, GNPS uploads in a database | 1. library off | 948 | 0.407 [0.381, 0.436] | 0.491 [0.464, 0.519] | +0.084 [+0.055, +0.114] | 31.3 → 39.1 % | 61.8 → 74.8 % |
| tier 1, GNPS uploads in a database | 2. no public spectrum | 948 | 0.386 [0.360, 0.411] | 0.467 [0.440, 0.494] | +0.081 [+0.053, +0.107] | 28.2 → 35.5 % | 61.8 → 74.8 % |
| tier 1, GNPS uploads in a database | 3. with public spectra | 818 | 0.767 [0.741, 0.793] | 0.743 [0.716, 0.771] | -0.025 [-0.042, -0.007] | 73.0 → 71.0 % | 84.1 → 82.6 % |
| … A: in COCONUT or a biological source | 1. library off | 706 | 0.545 [0.515, 0.575] | 0.594 [0.562, 0.624] | +0.049 [+0.014, +0.085] | 42.1 → 49.0 % | 80.6 → 82.2 % |
| … A: in COCONUT or a biological source | 2. no public spectrum | 706 | 0.516 [0.485, 0.545] | 0.564 [0.533, 0.595] | +0.048 [+0.015, +0.081] | 37.8 → 44.6 % | 80.6 → 82.2 % |
| … A: in COCONUT or a biological source | 3. with public spectra | 654 | 0.790 [0.760, 0.817] | 0.754 [0.721, 0.783] | -0.036 [-0.058, -0.014] | 74.5 → 71.9 % | 87.9 → 83.8 % |
| … B: in PubChem only | 1. library off | 242 | 0.006 [0.003, 0.009] | 0.192 [0.154, 0.232] | +0.185 [+0.149, +0.224] | 0.0 → 10.3 % | 7.0 → 53.3 % |
| … B: in PubChem only | 2. no public spectrum | 242 | 0.006 [0.003, 0.009] | 0.183 [0.148, 0.222] | +0.177 [+0.142, +0.211] | 0.0 → 9.1 % | 7.0 → 53.3 % |
| … B: in PubChem only | 3. with public spectra | 164 | 0.677 [0.605, 0.745] | 0.698 [0.628, 0.763] | +0.020 [+0.009, +0.036] | 67.1 → 67.7 % | 68.9 → 78.0 % |
| tier 1, GNPS uploads in no database | 1. library off | 1,010 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 0.0 → 0.0 % | 0.0 → 0.0 % |
| tier 1, GNPS uploads in no database | 2. no public spectrum | 1,010 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 0.0 → 0.0 % | 0.0 → 0.0 % |
| tier 1, GNPS uploads in no database | 3. with public spectra | 5 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 0.0 → 0.0 % | 0.0 → 0.0 % |
| **tier 1, all** | 1. library off | 2,146 | 0.246 [0.228, 0.262] | 0.267 [0.251, 0.284] | +0.021 [+0.008, +0.036] | 19.4 → 21.0 % | 35.7 → 41.3 % |
| **tier 1, all** | 2. no public spectrum | 2,146 | 0.226 [0.211, 0.243] | 0.250 [0.234, 0.267] | +0.024 [+0.011, +0.037] | 16.5 → 18.5 % | 35.6 → 41.3 % |
| **tier 1, all** | 3. with public spectra | 1,011 | 0.778 [0.755, 0.802] | 0.752 [0.727, 0.776] | -0.027 [-0.043, -0.011] | 73.5 → 71.2 % | 86.2 → 84.7 % |
| **tier 2, all** | 1. library off | 3,172 | 0.415 [0.401, 0.429] | 0.551 [0.535, 0.565] | +0.136 [+0.120, +0.152] | 30.1 → 43.5 % | 77.8 → 84.9 % |
| **tier 2, all** | 2. no public spectrum | 3,172 | 0.390 [0.377, 0.404] | 0.512 [0.498, 0.525] | +0.122 [+0.107, +0.137] | 26.9 → 38.0 % | 77.5 → 84.7 % |
| **tier 2, all** | 3. with public spectra | 3,148 | 0.798 [0.785, 0.810] | 0.812 [0.800, 0.824] | +0.014 [+0.008, +0.021] | 75.0 → 76.6 % | 89.9 → 90.5 % |

## The bars of section 8

| bar | set | molecules | reading | difference [95 % interval] | bar | verdict |
|---|---:|---:|---:|---:|---:|---:|
| C | **tier 2, all** (fewer than 10 PubMed records) | 1,606 | 0.244 → 0.563 | +0.319 [+0.297, +0.342] | +0.10, interval above 0 | held |
| C | … A: in COCONUT or a biological source (fewer than 10 PubMed records) | 182 | 0.366 → 0.694 | +0.328 [+0.256, +0.396] | +0.10, interval above 0 | held |
| D | **tier 1, test-like** | 188 | 0.749 → 0.572 | -0.177 [-0.246, -0.112] | lower end above −0.03 | **not held** |
| E | … B: in PubChem only | 242 | 0.006 → 0.192 | A at 1/3 − A at 0.15: +0.025 [+0.016, +0.033] | B ≥ 0.10; A within 0.02 | held |
| F | **tier 1, test-like** |  | one score − formula order | +0.096 [+0.061, +0.135] | above 0 (test-like) | held |
| F | tier 1, GNPS uploads in a database |  | one score − formula order | +0.233 [+0.209, +0.259] | above 0 (test-like) |  |
| F | **tier 2, all** |  | one score − formula order | +0.200 [+0.188, +0.213] | above 0 (test-like) |  |
| G | 400 molecules, 2.27 M candidates, 4 CPUs |  | 6.9 min (here); 19.3 min at Kaggle's speed |  | under 30 min | held |

## The blind control (bar C's molecules, library off)

The same score with the cosine taken to the tier's mean query embedding in place of the molecule's own spectra: with tier 1's own weights (`blind_same`), and with a, lambda and b fitted for the blind cosine (`blind_refit`).

| set | molecules | tier 1 − tier 0 | blind (same weights) − tier 0 | blind (refitted) − tier 0 | share of the gain surviving (same) | (refitted) |
|---|---:|---:|---:|---:|---:|---:|
| **tier 2, all** | 1,606 | +0.319 [+0.297, +0.342] | -0.145 [-0.161, -0.130] | -0.043 [-0.055, -0.032] | -0.455 | -0.135 |
| … A: in COCONUT or a biological source | 182 | +0.328 [+0.256, +0.396] | -0.170 [-0.236, -0.107] | -0.026 [-0.064, +0.010] | -0.519 | -0.081 |

| set | reading | blind (same weights) | blind (refitted) | tier 1 − blind (same) |
|---|---:|---:|---:|---:|
| **tier 1, test-like** | 1. library off | 0.061 [0.041, 0.084] | 0.672 [0.617, 0.729] | +0.511 [+0.451, +0.570] |
| **tier 1, test-like** | 2. no public spectrum | 0.059 [0.040, 0.081] | 0.574 [0.520, 0.630] | +0.445 [+0.391, +0.495] |
| **tier 1, test-like** | 3. with public spectra | 0.694 [0.630, 0.754] | 0.824 [0.778, 0.868] | +0.117 [+0.076, +0.161] |
| tier 1, GNPS uploads in a database | 1. library off | 0.126 [0.110, 0.144] | 0.388 [0.361, 0.415] | +0.365 [+0.336, +0.393] |
| tier 1, GNPS uploads in a database | 2. no public spectrum | 0.121 [0.105, 0.138] | 0.367 [0.341, 0.393] | +0.345 [+0.319, +0.373] |
| tier 1, GNPS uploads in a database | 3. with public spectra | 0.676 [0.644, 0.706] | 0.760 [0.732, 0.786] | +0.066 [+0.051, +0.082] |
| … A: in COCONUT or a biological source | 1. library off | 0.167 [0.146, 0.189] | 0.519 [0.489, 0.549] | +0.426 [+0.392, +0.460] |
| … A: in COCONUT or a biological source | 2. no public spectrum | 0.162 [0.141, 0.183] | 0.492 [0.462, 0.522] | +0.402 [+0.372, +0.436] |
| … A: in COCONUT or a biological source | 3. with public spectra | 0.676 [0.642, 0.709] | 0.780 [0.753, 0.810] | +0.078 [+0.059, +0.098] |
| … B: in PubChem only | 1. library off | 0.007 [0.001, 0.018] | 0.004 [0.001, 0.008] | +0.184 [+0.147, +0.223] |
| … B: in PubChem only | 2. no public spectrum | 0.004 [0.001, 0.009] | 0.003 [0.001, 0.006] | +0.178 [+0.143, +0.216] |
| … B: in PubChem only | 3. with public spectra | 0.677 [0.604, 0.747] | 0.677 [0.607, 0.747] | +0.021 [+0.009, +0.038] |
| tier 1, GNPS uploads in no database | 1. library off | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] |
| tier 1, GNPS uploads in no database | 2. no public spectrum | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] |
| tier 1, GNPS uploads in no database | 3. with public spectra | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] |
| **tier 1, all** | 1. library off | 0.061 [0.053, 0.070] | 0.230 [0.214, 0.246] | +0.206 [+0.190, +0.222] |
| **tier 1, all** | 2. no public spectrum | 0.059 [0.051, 0.067] | 0.213 [0.198, 0.229] | +0.192 [+0.177, +0.207] |
| **tier 1, all** | 3. with public spectra | 0.676 [0.648, 0.704] | 0.768 [0.744, 0.792] | +0.075 [+0.060, +0.090] |
| **tier 2, all** | 1. library off | 0.103 [0.096, 0.111] | 0.371 [0.357, 0.386] | +0.447 [+0.432, +0.463] |
| **tier 2, all** | 2. no public spectrum | 0.099 [0.092, 0.106] | 0.349 [0.336, 0.363] | +0.412 [+0.397, +0.427] |
| **tier 2, all** | 3. with public spectra | 0.747 [0.731, 0.760] | 0.789 [0.777, 0.802] | +0.065 [+0.058, +0.073] |

## Variants, library off and no public spectrum

MRR@25. At q = 0.15 and 0.50 (each with its own fit), in brackets the difference from tier 0 at the same q; for b halved or doubled, the adduct weights as a plain mean or re-fitted (each with its own fit), and formula order (the formula's rank first, tier 1's score within it), the difference from tier 1 as shipped (q = 1/3, the archive's adduct weights). All paired by molecule.

### 1. library off

| set | q 0.15 | q 1/3 | q 0.50 | b / 2 | b × 2 | adduct: plain mean | adduct: re-fitted | formula order |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 0.499 (-0.241 [-0.309, -0.170]) | 0.572 | 0.629 (-0.121 [-0.185, -0.055]) | 0.606 (+0.034 [+0.020, +0.051]) | 0.541 (-0.031 [-0.045, -0.019]) | 0.554 (-0.018 [-0.037, -0.001]) | 0.569 (-0.003 [-0.015, +0.009]) | 0.476 (-0.096 [-0.135, -0.060]) |
| tier 1, GNPS uploads in a database | 0.466 (+0.069 [+0.040, +0.098]) | 0.491 | 0.503 (+0.087 [+0.058, +0.115]) | 0.468 (-0.023 [-0.033, -0.014]) | 0.442 (-0.049 [-0.062, -0.037]) | 0.476 (-0.015 [-0.022, -0.007]) | 0.496 (+0.005 [+0.001, +0.010]) | 0.258 (-0.233 [-0.259, -0.208]) |
| … A: in COCONUT or a biological source | 0.569 (+0.038 [+0.000, +0.076]) | 0.594 | 0.606 (+0.049 [+0.013, +0.083]) | 0.606 (+0.013 [+0.008, +0.018]) | 0.508 (-0.086 [-0.102, -0.071]) | 0.583 (-0.011 [-0.020, -0.002]) | 0.597 (+0.004 [-0.001, +0.009]) | 0.326 (-0.268 [-0.299, -0.238]) |
| … B: in PubChem only | 0.167 (+0.161 [+0.125, +0.198]) | 0.192 | 0.205 (+0.198 [+0.159, +0.238]) | 0.063 (-0.128 [-0.160, -0.098]) | 0.249 (+0.057 [+0.041, +0.075]) | 0.167 (-0.025 [-0.041, -0.011]) | 0.202 (+0.010 [+0.002, +0.021]) | 0.062 (-0.130 [-0.164, -0.096]) |
| tier 1, GNPS uploads in no database | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) |
| **tier 1, all** | 0.250 (+0.009 [-0.005, +0.024]) | 0.267 | 0.278 (+0.028 [+0.014, +0.042]) | 0.260 (-0.007 [-0.012, -0.003]) | 0.242 (-0.024 [-0.030, -0.018]) | 0.259 (-0.008 [-0.012, -0.004]) | 0.269 (+0.002 [-0.000, +0.004]) | 0.156 (-0.111 [-0.124, -0.099]) |
| **tier 2, all** | 0.526 (+0.117 [+0.101, +0.134]) | 0.551 | 0.565 (+0.147 [+0.131, +0.163]) | 0.563 (+0.012 [+0.009, +0.015]) | 0.524 (-0.027 [-0.030, -0.023]) | 0.536 (-0.015 [-0.019, -0.010]) | 0.549 (-0.002 [-0.005, +0.001]) | 0.351 (-0.200 [-0.212, -0.187]) |

### 2. no public spectrum

| set | q 0.15 | q 1/3 | q 0.50 | b / 2 | b × 2 | adduct: plain mean | adduct: re-fitted | formula order |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 0.449 (-0.179 [-0.240, -0.118]) | 0.504 | 0.549 (-0.086 [-0.141, -0.030]) | 0.532 (+0.029 [+0.016, +0.044]) | 0.479 (-0.024 [-0.036, -0.014]) | 0.491 (-0.012 [-0.030, +0.002]) | 0.508 (+0.004 [-0.002, +0.012]) | 0.419 (-0.085 [-0.122, -0.053]) |
| tier 1, GNPS uploads in a database | 0.445 (+0.069 [+0.042, +0.096]) | 0.467 | 0.479 (+0.084 [+0.057, +0.111]) | 0.444 (-0.022 [-0.032, -0.014]) | 0.419 (-0.048 [-0.060, -0.036]) | 0.452 (-0.015 [-0.022, -0.008]) | 0.471 (+0.005 [+0.001, +0.009]) | 0.244 (-0.222 [-0.248, -0.199]) |
| … A: in COCONUT or a biological source | 0.543 (+0.040 [+0.003, +0.074]) | 0.564 | 0.576 (+0.048 [+0.014, +0.081]) | 0.576 (+0.012 [+0.007, +0.017]) | 0.481 (-0.083 [-0.098, -0.068]) | 0.552 (-0.012 [-0.021, -0.004]) | 0.567 (+0.003 [-0.001, +0.008]) | 0.309 (-0.255 [-0.286, -0.226]) |
| … B: in PubChem only | 0.160 (+0.154 [+0.121, +0.188]) | 0.183 | 0.196 (+0.189 [+0.151, +0.226]) | 0.060 (-0.123 [-0.153, -0.095]) | 0.238 (+0.055 [+0.039, +0.073]) | 0.158 (-0.025 [-0.039, -0.013]) | 0.193 (+0.010 [+0.002, +0.020]) | 0.057 (-0.126 [-0.161, -0.095]) |
| tier 1, GNPS uploads in no database | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) |
| **tier 1, all** | 0.236 (+0.015 [+0.001, +0.028]) | 0.250 | 0.260 (+0.029 [+0.017, +0.043]) | 0.243 (-0.007 [-0.012, -0.003]) | 0.227 (-0.023 [-0.029, -0.018]) | 0.242 (-0.008 [-0.011, -0.005]) | 0.253 (+0.003 [+0.001, +0.005]) | 0.145 (-0.106 [-0.118, -0.095]) |
| **tier 2, all** | 0.490 (+0.106 [+0.091, +0.121]) | 0.512 | 0.524 (+0.131 [+0.117, +0.146]) | 0.522 (+0.011 [+0.008, +0.013]) | 0.486 (-0.026 [-0.030, -0.022]) | 0.498 (-0.014 [-0.018, -0.010]) | 0.510 (-0.002 [-0.005, +0.001]) | 0.323 (-0.189 [-0.201, -0.177]) |

## By the answer's PubMed records, re-weighted, by ion mode and by a well-read adduct (tier 1, base tier 0)

### 1. library off

| set | PubMed 0 | PubMed 1-9 | PubMed 10-99 | PubMed 100+ | re-weighted to COCONUT's mix | by ion mode | by an [M+H]+ or [M−H]− spectrum |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 6: 0.250 → 0.764 | 17: 0.363 → 0.498 | 37: 0.615 → 0.483 | 125: 0.883 → 0.613 | 0.273 → 0.697 (n_eff 9) | positive only 84: 0.746 → 0.551; negative only 13: 0.634 → 0.649; both 91: 0.769 → 0.580 | with [M+H]+ or [M-H]- 175: 0.735 → 0.581; without 13: 0.949 → 0.451 |
| tier 1, GNPS uploads in a database | 210: 0.079 → 0.397 | 177: 0.291 → 0.501 | 210: 0.571 → 0.638 | 252: 0.786 → 0.632 | 0.115 → 0.377 (n_eff 314) | positive only 948: 0.407 → 0.491 | with [M+H]+ or [M-H]- 922: 0.407 → 0.496; without 26: 0.405 → 0.294 |
| … A: in COCONUT or a biological source | 71: 0.226 → 0.698 | 111: 0.456 → 0.691 | 199: 0.603 → 0.671 | 252: 0.786 → 0.632 | 0.248 → 0.624 (n_eff 110) | positive only 706: 0.545 → 0.594 | with [M+H]+ or [M-H]- 690: 0.542 → 0.599; without 16: 0.648 → 0.370 |
| … B: in PubChem only | 139: 0.004 → 0.244 | 66: 0.014 → 0.182 | 11: 0.000 → 0.039 | – | 0.005 → 0.205 (n_eff 196) | positive only 242: 0.006 → 0.192 | with [M+H]+ or [M-H]- 232: 0.006 → 0.192; without 10: 0.017 → 0.172 |
| tier 1, GNPS uploads in no database | – | – | – | – | not estimable | positive only 1,010: 0.000 → 0.000 | with [M+H]+ or [M-H]- 991: 0.000 → 0.000; without 19: 0.000 → 0.000 |
| **tier 1, all** | 216: 0.084 → 0.408 | 194: 0.297 → 0.501 | 247: 0.578 → 0.615 | 377: 0.818 → 0.626 | 0.064 → 0.207 (n_eff 324) | positive only 2,042: 0.220 → 0.251; negative only 13: 0.634 → 0.649; both 91: 0.769 → 0.580 | with [M+H]+ or [M-H]- 2,088: 0.241 → 0.268; without 58: 0.394 → 0.233 |
| **tier 2, all** | 651: 0.152 → 0.660 | 955: 0.306 → 0.497 | 608: 0.544 → 0.610 | 709: 0.838 → 0.666 | 0.174 → 0.578 (n_eff 1003) | positive only 1,346: 0.410 → 0.530; negative only 368: 0.373 → 0.504; both 1,458: 0.430 → 0.581 | with [M+H]+ or [M-H]- 2,992: 0.417 → 0.560; without 180: 0.378 → 0.392 |

### 2. no public spectrum

| set | PubMed 0 | PubMed 1-9 | PubMed 10-99 | PubMed 100+ | re-weighted to COCONUT's mix | by ion mode | by an [M+H]+ or [M−H]− spectrum |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 6: 0.139 → 0.653 | 17: 0.353 → 0.488 | 37: 0.522 → 0.393 | 125: 0.746 → 0.543 | 0.184 → 0.607 (n_eff 9) | positive only 84: 0.664 → 0.496; negative only 13: 0.634 → 0.635; both 91: 0.608 → 0.492 | with [M+H]+ or [M-H]- 175: 0.612 → 0.507; without 13: 0.949 → 0.451 |
| tier 1, GNPS uploads in a database | 210: 0.077 → 0.366 | 177: 0.277 → 0.483 | 210: 0.552 → 0.614 | 252: 0.733 → 0.600 | 0.110 → 0.351 (n_eff 314) | positive only 948: 0.386 → 0.467 | with [M+H]+ or [M-H]- 922: 0.386 → 0.471; without 26: 0.380 → 0.293 |
| … A: in COCONUT or a biological source | 71: 0.220 → 0.628 | 111: 0.434 → 0.666 | 199: 0.583 → 0.646 | 252: 0.733 → 0.600 | 0.240 → 0.570 (n_eff 110) | positive only 706: 0.516 → 0.564 | with [M+H]+ or [M-H]- 690: 0.514 → 0.568; without 16: 0.606 → 0.370 |
| … B: in PubChem only | 139: 0.004 → 0.233 | 66: 0.014 → 0.174 | 11: 0.000 → 0.039 | – | 0.005 → 0.195 (n_eff 196) | positive only 242: 0.006 → 0.183 | with [M+H]+ or [M-H]- 232: 0.006 → 0.183; without 10: 0.017 → 0.168 |
| tier 1, GNPS uploads in no database | – | – | – | – | not estimable | positive only 1,010: 0.000 → 0.000 | with [M+H]+ or [M-H]- 991: 0.000 → 0.000; without 19: 0.000 → 0.000 |
| **tier 1, all** | 216: 0.079 → 0.374 | 194: 0.284 → 0.483 | 247: 0.548 → 0.581 | 377: 0.737 → 0.581 | 0.061 → 0.192 (n_eff 324) | positive only 2,042: 0.206 → 0.237; negative only 13: 0.634 → 0.635; both 91: 0.608 → 0.492 | with [M+H]+ or [M-H]- 2,088: 0.222 → 0.251; without 58: 0.383 → 0.232 |
| **tier 2, all** | 651: 0.146 → 0.598 | 955: 0.287 → 0.466 | 608: 0.508 → 0.562 | 709: 0.788 → 0.630 | 0.165 → 0.526 (n_eff 1003) | positive only 1,346: 0.388 → 0.498; negative only 368: 0.342 → 0.454; both 1,458: 0.404 → 0.539 | with [M+H]+ or [M-H]- 2,992: 0.393 → 0.520; without 180: 0.345 → 0.371 |

### 3. with public spectra

| set | PubMed 0 | PubMed 1-9 | PubMed 10-99 | PubMed 100+ | re-weighted to COCONUT's mix | by ion mode | by an [M+H]+ or [M−H]− spectrum |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 6: 0.583 → 0.889 | 17: 0.596 → 0.648 | 37: 0.768 → 0.763 | 125: 0.938 → 0.863 | 0.579 → 0.826 (n_eff 9) | positive only 84: 0.877 → 0.825; negative only 13: 0.685 → 0.756; both 91: 0.843 → 0.805 | with [M+H]+ or [M-H]- 175: 0.840 → 0.816; without 13: 0.949 → 0.737 |
| tier 1, GNPS uploads in a database | 150: 0.748 → 0.812 | 148: 0.863 → 0.881 | 191: 0.846 → 0.836 | 246: 0.919 → 0.795 | 0.694 → 0.742 (n_eff 226) | positive only 818: 0.767 → 0.743 | with [M+H]+ or [M-H]- 798: 0.773 → 0.752; without 20: 0.518 → 0.364 |
| … A: in COCONUT or a biological source | 59: 0.766 → 0.878 | 100: 0.897 → 0.919 | 183: 0.850 → 0.840 | 246: 0.919 → 0.795 | 0.713 → 0.796 (n_eff 91) | positive only 654: 0.790 → 0.754 | with [M+H]+ or [M-H]- 639: 0.792 → 0.761; without 15: 0.691 → 0.456 |
| … B: in PubChem only | 91: 0.736 → 0.769 | 48: 0.794 → 0.802 | 8: 0.750 → 0.750 | – | 0.670 → 0.695 (n_eff 130) | positive only 164: 0.677 → 0.698 | with [M+H]+ or [M-H]- 159: 0.699 → 0.717; without 5: 0.000 → 0.087 |
| tier 1, GNPS uploads in no database | – | – | – | – | not estimable | positive only 5: 0.000 → 0.000 | with [M+H]+ or [M-H]- 4: 0.000 → 0.000; without 1: 0.000 → 0.000 |
| **tier 1, all** | 156: 0.742 → 0.815 | 165: 0.836 → 0.857 | 228: 0.833 → 0.824 | 371: 0.925 → 0.818 | 0.693 → 0.749 (n_eff 236) | positive only 907: 0.773 → 0.746; negative only 13: 0.685 → 0.756; both 91: 0.843 → 0.805 | with [M+H]+ or [M-H]- 977: 0.782 → 0.760; without 34: 0.668 → 0.496 |
| **tier 2, all** | 642: 0.828 → 0.886 | 945: 0.832 → 0.856 | 604: 0.868 → 0.875 | 709: 0.943 → 0.916 | 0.764 → 0.811 (n_eff 989) | positive only 1,329: 0.768 → 0.774; negative only 364: 0.618 → 0.679; both 1,455: 0.870 → 0.880 | with [M+H]+ or [M-H]- 2,972: 0.806 → 0.822; without 176: 0.659 → 0.643 |

## The answer's rank within its own formula under the cosine alone

| set | answers among the candidates | MRR within the formula | first | median rank | within 25 | MRR, blind cosine | annotated answers: MRR among the formula's annotated candidates |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 185 | 0.295 | 15.7 % | 6 | 79.5 % | 0.015 | 185: 0.553 |
| tier 1, GNPS uploads in a database | 849 | 0.277 | 15.4 % | 8 | 66.9 % | 0.041 | 633: 0.672 |
| … A: in COCONUT or a biological source | 633 | 0.247 | 13.4 % | 11 | 63.3 % | 0.032 | 633: 0.672 |
| … B: in PubChem only | 216 | 0.363 | 21.3 % | 4 | 77.3 % | 0.068 | – |
| **tier 1, all** | 1,034 | 0.280 | 15.5 % | 8 | 69.2 % | 0.036 | 818: 0.645 |
| **tier 2, all** | 2,923 | 0.342 | 21.6 % | 6 | 73.2 % | 0.036 | 2,923: 0.593 |

## The library rule's variants under tier 1's order (a side reading; nothing is changed)

MRR@25 under tier 1's score with the library rule varied: the candidate's library cosine as the mean over the query spectra (the shipped rule) or the best, at cut-offs 0.6, 0.7 and 0.8. A choice could be made on the fit sets (tier 2, the GNPS uploads in a database); the test-like slice and the GNPS uploads in no database only read it. Paired difference against the shipped mean ≥ 0.7.

### 2. no public spectrum

| set | role | mean >= 0.6 | mean >= 0.7 | mean >= 0.8 | max >= 0.6 | max >= 0.7 | max >= 0.8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | reads only | 0.475 (-0.029 [-0.043, -0.017]) | 0.504 | 0.547 (+0.044 [+0.024, +0.065]) | 0.411 (-0.092 [-0.119, -0.066]) | 0.454 (-0.050 [-0.070, -0.033]) | 0.485 (-0.019 [-0.036, -0.003]) |
| tier 1, GNPS uploads in a database | fit set: could choose | 0.451 (-0.016 [-0.021, -0.011]) | 0.467 | 0.477 (+0.011 [+0.007, +0.015]) | 0.436 (-0.030 [-0.038, -0.023]) | 0.453 (-0.014 [-0.019, -0.009]) | 0.466 (-0.001 [-0.007, +0.004]) |
| … A: in COCONUT or a biological source | fit set: could choose | 0.545 (-0.019 [-0.026, -0.013]) | 0.564 | 0.577 (+0.013 [+0.008, +0.019]) | 0.526 (-0.038 [-0.048, -0.028]) | 0.547 (-0.017 [-0.024, -0.011]) | 0.564 (+0.000 [-0.007, +0.007]) |
| … B: in PubChem only | fit set: could choose | 0.178 (-0.005 [-0.013, -0.000]) | 0.183 | 0.185 (+0.003 [+0.000, +0.007]) | 0.175 (-0.008 [-0.016, -0.002]) | 0.178 (-0.005 [-0.011, -0.000]) | 0.180 (-0.003 [-0.008, +0.001]) |
| tier 1, GNPS uploads in no database | reads only | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) |
| **tier 1, all** | reads only | 0.241 (-0.009 [-0.012, -0.007]) | 0.250 | 0.259 (+0.009 [+0.006, +0.011]) | 0.229 (-0.021 [-0.026, -0.018]) | 0.240 (-0.010 [-0.013, -0.008]) | 0.248 (-0.002 [-0.005, +0.001]) |
| **tier 2, all** | fit set: could choose | 0.490 (-0.021 [-0.025, -0.018]) | 0.512 | 0.528 (+0.016 [+0.013, +0.019]) | 0.399 (-0.113 [-0.121, -0.105]) | 0.430 (-0.082 [-0.088, -0.075]) | 0.461 (-0.051 [-0.057, -0.045]) |

### 3. with public spectra

| set | role | mean >= 0.6 | mean >= 0.7 | mean >= 0.8 | max >= 0.6 | max >= 0.7 | max >= 0.8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | reads only | 0.848 (+0.037 [+0.014, +0.063]) | 0.811 | 0.746 (-0.065 [-0.100, -0.031]) | 0.919 (+0.108 [+0.072, +0.150]) | 0.913 (+0.102 [+0.065, +0.143]) | 0.868 (+0.057 [+0.018, +0.093]) |
| tier 1, GNPS uploads in a database | fit set: could choose | 0.768 (+0.025 [+0.016, +0.035]) | 0.743 | 0.670 (-0.072 [-0.089, -0.057]) | 0.780 (+0.037 [+0.024, +0.051]) | 0.768 (+0.025 [+0.013, +0.037]) | 0.722 (-0.021 [-0.036, -0.005]) |
| … A: in COCONUT or a biological source | fit set: could choose | 0.767 (+0.013 [+0.006, +0.021]) | 0.754 | 0.716 (-0.038 [-0.051, -0.026]) | 0.783 (+0.029 [+0.016, +0.043]) | 0.775 (+0.021 [+0.009, +0.035]) | 0.747 (-0.007 [-0.020, +0.007]) |
| … B: in PubChem only | fit set: could choose | 0.773 (+0.076 [+0.040, +0.118]) | 0.698 | 0.490 (-0.207 [-0.267, -0.152]) | 0.767 (+0.070 [+0.034, +0.110]) | 0.739 (+0.041 [+0.013, +0.073]) | 0.622 (-0.076 [-0.129, -0.024]) |
| tier 1, GNPS uploads in no database | reads only | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) | 0.000 (+0.000 [+0.000, +0.000]) |
| **tier 1, all** | reads only | 0.779 (+0.028 [+0.018, +0.037]) | 0.752 | 0.681 (-0.070 [-0.085, -0.056]) | 0.802 (+0.050 [+0.037, +0.064]) | 0.791 (+0.040 [+0.027, +0.052]) | 0.746 (-0.006 [-0.021, +0.009]) |
| **tier 2, all** | fit set: could choose | 0.826 (+0.014 [+0.011, +0.018]) | 0.812 | 0.776 (-0.035 [-0.042, -0.030]) | 0.820 (+0.008 [+0.001, +0.015]) | 0.820 (+0.008 [+0.001, +0.015]) | 0.816 (+0.004 [-0.003, +0.011]) |

## Checked against the stage

The places computed here equal the stage's own (recall.py's runs), molecule by molecule:

| configuration = stage run | molecules | places that differ |
|---|---:|---:|
| t0/nolib = nolib | 5,318 | 0 |
| t0/hide_answer = hide_answer | 5,318 | 0 |
| t0/hide_queries = hide_queries | 5,318 | 0 |
| t0_q15/nolib = nolib_q15 | 5,318 | 0 |
| t0_q50/nolib = nolib_q50 | 5,318 | 0 |
| t1/nolib = t1_nolib | 5,318 | 0 |
| t1/hide_answer = t1_hide_answer | 5,318 | 0 |
| t1/hide_queries = t1_hide_queries | 5,318 | 0 |
