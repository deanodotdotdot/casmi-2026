# Ranker checkpoints on the evaluation datasets

2026-11-12. Checkpoints: final30 (`00120a542f2c`), real60 (`3c05b9cf595b`), sim50 (`75377ed06b3f`), sim67 (`247494853cca`). Differences are against **sim50**, paired by molecule.
View `up_to_3_spectra`. Written by [`scripts/compare_checkpoints.py`](scripts/compare_checkpoints.py); every figure, with hit@25 and more strata, is in [`comparison.json`](comparison.json). MRR@25 [95 % bootstrap interval over molecules].

**Tier 1 uses the weights fitted for final30 for every checkpoint** (a, λ and b of `pipeline/isomer_rank/weights.py`). A checkpoint whose cosines are spread differently is mis-weighted there for reasons that are not its ranking. **The ranker-alone reading** (every candidate ordered by the checkpoint's cosine only; a tie counts against the answer) **is free of that.**

## CASMI 2022, board-like (468 molecules)

The yardstick: read only, nothing fitted on it. Board-like is tier 1 with the query's own library twins hidden and a molecule known only through the libraries scored 0 (final30: 0.302 on the evaluation page).

| checkpoint | tier 1 board-like | hit@25 | − base | ranker alone | hit@25 | − base |
|---|---|---|---|---|---|---|
| final30 | 0.302 [0.267, 0.338] | 0.615 [0.571, 0.660] | −0.026 [−0.048, −0.006] | 0.198 [0.170, 0.226] | 0.528 [0.483, 0.575] | −0.036 [−0.064, −0.008] |
| real60 | 0.293 [0.259, 0.329] | 0.613 [0.571, 0.656] | −0.035 [−0.056, −0.015] | 0.209 [0.181, 0.238] | 0.526 [0.479, 0.571] | −0.025 [−0.056, +0.004] |
| sim50 | 0.328 [0.292, 0.365] | 0.660 [0.620, 0.703] | base | 0.234 [0.204, 0.264] | 0.592 [0.547, 0.635] | base |
| sim67 | 0.327 [0.292, 0.362] | 0.654 [0.613, 0.694] | −0.001 [−0.017, +0.013] | 0.233 [0.203, 0.265] | 0.583 [0.538, 0.626] | −0.001 [−0.022, +0.021] |

## CASMI 2022, by whether the answer has a simulated spectrum

"In the list": any accepted answer key of the molecule is in `build/glacier/structures.parquet`, the structures simulated for the sim50 run. The list holds annotated structures without a library spectrum only, so the split also separates answers that final30 never saw from the rest. The last row is the control for that: molecules final30 never saw whose answer is not in the list.

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| in the list | 191 | final30 | 0.315 [0.264, 0.365] | −0.033 [−0.075, +0.009] | 0.161 [0.126, 0.197] | −0.024 [−0.064, +0.015] |
|  |  | real60 | 0.298 [0.249, 0.346] | −0.051 [−0.092, −0.009] | 0.168 [0.129, 0.205] | −0.017 [−0.059, +0.023] |
|  |  | sim50 | 0.348 [0.295, 0.397] | base | 0.185 [0.148, 0.226] | base |
|  |  | sim67 | 0.339 [0.289, 0.390] | −0.009 [−0.039, +0.022] | 0.185 [0.147, 0.226] | −0.000 [−0.034, +0.034] |
| not in the list | 277 | final30 | 0.293 [0.244, 0.344] | −0.021 [−0.041, −0.003] | 0.224 [0.185, 0.262] | −0.044 [−0.083, −0.005] |
|  |  | real60 | 0.290 [0.244, 0.340] | −0.024 [−0.045, −0.005] | 0.237 [0.195, 0.279] | −0.030 [−0.071, +0.011] |
|  |  | sim50 | 0.314 [0.268, 0.366] | base | 0.268 [0.227, 0.308] | base |
|  |  | sim67 | 0.319 [0.271, 0.371] | +0.004 [−0.009, +0.018] | 0.266 [0.224, 0.307] | −0.002 [−0.029, +0.026] |
| not in the list, final30 never saw it | 205 | final30 | 0.168 [0.125, 0.214] | −0.028 [−0.049, −0.009] | 0.209 [0.164, 0.259] | −0.066 [−0.112, −0.020] |
|  |  | real60 | 0.170 [0.127, 0.216] | −0.026 [−0.048, −0.006] | 0.203 [0.160, 0.250] | −0.072 [−0.121, −0.028] |
|  |  | sim50 | 0.196 [0.150, 0.242] | base | 0.276 [0.223, 0.332] | base |
|  |  | sim67 | 0.199 [0.154, 0.245] | +0.003 [−0.015, +0.020] | 0.250 [0.201, 0.301] | −0.026 [−0.059, +0.010] |

## CASMI 2022, by the polarity of the query spectra

The simulated spectra are all [M+H]+, so the negative-only molecules are a control group.

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| positive only | 284 | final30 | 0.333 [0.286, 0.382] | −0.024 [−0.051, +0.003] | 0.206 [0.170, 0.245] | −0.053 [−0.094, −0.015] |
|  |  | real60 | 0.321 [0.273, 0.371] | −0.036 [−0.061, −0.010] | 0.224 [0.182, 0.265] | −0.035 [−0.081, +0.007] |
|  |  | sim50 | 0.357 [0.306, 0.406] | base | 0.259 [0.217, 0.301] | base |
|  |  | sim67 | 0.373 [0.322, 0.422] | +0.016 [−0.002, +0.032] | 0.269 [0.229, 0.311] | +0.010 [−0.020, +0.038] |
| negative only | 182 | final30 | 0.254 [0.205, 0.303] | −0.031 [−0.066, +0.002] | 0.188 [0.147, 0.232] | −0.010 [−0.052, +0.031] |
|  |  | real60 | 0.252 [0.204, 0.300] | −0.033 [−0.070, +0.004] | 0.188 [0.148, 0.231] | −0.009 [−0.053, +0.034] |
|  |  | sim50 | 0.285 [0.232, 0.338] | base | 0.198 [0.155, 0.245] | base |
|  |  | sim67 | 0.256 [0.209, 0.306] | −0.029 [−0.056, −0.003] | 0.177 [0.136, 0.222] | −0.021 [−0.057, +0.016] |

## The other datasets, molecules final30 never saw

final30 trained on most of the other datasets' molecules, so only the molecules it never saw compare it fairly with a new checkpoint (and the new checkpoints' own training sets decide which molecules are new to them).

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| casmi2017 | 49 | final30 | 0.477 [0.362, 0.600] | −0.053 [−0.128, +0.025] | 0.165 [0.097, 0.240] | −0.039 [−0.121, +0.037] |
|  |  | real60 | 0.491 [0.375, 0.607] | −0.039 [−0.108, +0.027] | 0.210 [0.139, 0.287] | +0.006 [−0.084, +0.090] |
|  |  | sim50 | 0.530 [0.417, 0.648] | base | 0.204 [0.126, 0.292] | base |
|  |  | sim67 | 0.489 [0.376, 0.604] | −0.040 [−0.089, −0.004] | 0.204 [0.128, 0.284] | −0.000 [−0.047, +0.041] |
| enveda_natural_products | 171 | final30 | 0.789 [0.734, 0.840] | −0.019 [−0.046, +0.005] | 0.272 [0.225, 0.322] | −0.074 [−0.128, −0.022] |
|  |  | real60 | 0.792 [0.738, 0.842] | −0.016 [−0.043, +0.009] | 0.309 [0.258, 0.360] | −0.037 [−0.092, +0.017] |
|  |  | sim50 | 0.808 [0.757, 0.858] | base | 0.346 [0.294, 0.401] | base |
|  |  | sim67 | 0.798 [0.746, 0.847] | −0.010 [−0.033, +0.009] | 0.357 [0.305, 0.413] | +0.010 [−0.036, +0.053] |
| timsbench_plant_standards | 17 | final30 | 0.824 [0.696, 0.961] | −0.039 [−0.118, +0.000] | 0.184 [0.055, 0.352] | −0.001 [−0.091, +0.092] |
|  |  | real60 | 0.833 [0.706, 0.941] | −0.029 [−0.147, +0.088] | 0.157 [0.078, 0.240] | −0.028 [−0.132, +0.073] |
|  |  | sim50 | 0.863 [0.735, 0.971] | base | 0.185 [0.073, 0.320] | base |
|  |  | sim67 | 0.882 [0.793, 0.971] | +0.020 [−0.069, +0.098] | 0.232 [0.104, 0.391] | +0.048 [−0.021, +0.128] |

## Definitions

- **tier 1 board-like** (`tier1_board_like`): tier 1, the query's own library twins hidden, a molecule whose structure is known only through the libraries scored 0.
- **tier 1, twins hidden** (`tier1_twins_hidden`): tier 1, the query's own library twins hidden (tier 0's promoted candidates first, then tier 1's library-off order).
- **tier 1, library off** (`tier1_library_off`): tier 1, library rule off.
- **ranker alone** (`ranker_alone`): every candidate ordered by the checkpoint's cosine alone (no prior, no formula term, no library rule); ties against the answer.
- **Paired differences**: 2,000 resamples of the molecules (seed 0), the same resamples for every checkpoint; percentiles 2.5 and 97.5.
- Strata with fewer than 10 molecules are left out. final30's exposure (`trained_on`) is final30's training set, not the new checkpoints'.
