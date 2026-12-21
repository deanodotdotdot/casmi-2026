# Ranker checkpoints on the evaluation datasets

2026-11-12. Checkpoints: final30 (`00120a542f2c`), real60 (`3c05b9cf595b`), sim50 (`75377ed06b3f`), real60_best (`3214867e0710`), sim50_best (`6155de44d7d6`). Differences are against **real60**, paired by molecule.
View `up_to_3_spectra`. Written by [`scripts/compare_checkpoints.py`](scripts/compare_checkpoints.py); every figure, with hit@25 and more strata, is in [`comparison.json`](comparison.json). MRR@25 [95 % bootstrap interval over molecules].

**Tier 1 uses the weights fitted for final30 for every checkpoint** (a, λ and b of `pipeline/isomer_rank/weights.py`). A checkpoint whose cosines are spread differently is mis-weighted there for reasons that are not its ranking. **The ranker-alone reading** (every candidate ordered by the checkpoint's cosine only; a tie counts against the answer) **is free of that.**

## CASMI 2022, board-like (468 molecules)

The yardstick: read only, nothing fitted on it. Board-like is tier 1 with the query's own library twins hidden and a molecule known only through the libraries scored 0 (final30: 0.302 on the evaluation page).

| checkpoint | tier 1 board-like | hit@25 | − base | ranker alone | hit@25 | − base |
|---|---|---|---|---|---|---|
| final30 | 0.302 [0.267, 0.337] | 0.615 [0.571, 0.660] | +0.009 [−0.005, +0.023] | 0.198 [0.170, 0.226] | 0.528 [0.483, 0.575] | −0.011 [−0.031, +0.009] |
| real60 | 0.292 [0.259, 0.328] | 0.611 [0.568, 0.656] | base | 0.209 [0.181, 0.238] | 0.526 [0.479, 0.571] | base |
| sim50 | 0.327 [0.292, 0.364] | 0.662 [0.622, 0.705] | +0.035 [+0.015, +0.056] | 0.234 [0.204, 0.264] | 0.592 [0.547, 0.635] | +0.025 [−0.004, +0.056] |
| real60_best | 0.299 [0.266, 0.335] | 0.626 [0.583, 0.671] | +0.007 [+0.001, +0.014] | 0.208 [0.179, 0.236] | 0.541 [0.496, 0.586] | −0.001 [−0.008, +0.006] |
| sim50_best | 0.323 [0.287, 0.358] | 0.656 [0.615, 0.699] | +0.030 [+0.010, +0.052] | 0.223 [0.194, 0.253] | 0.568 [0.521, 0.611] | +0.014 [−0.014, +0.046] |

## CASMI 2022, by whether the answer has a simulated spectrum

"In the list": any accepted answer key of the molecule is in `build/glacier/structures.parquet`, the structures simulated for the sim50 run. The list holds annotated structures without a library spectrum only, so the split also separates answers that final30 never saw from the rest. The last row is the control for that: molecules final30 never saw whose answer is not in the list.

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| in the list | 191 | final30 | 0.315 [0.264, 0.365] | +0.017 [−0.015, +0.048] | 0.161 [0.126, 0.197] | −0.007 [−0.033, +0.019] |
|  |  | real60 | 0.298 [0.249, 0.346] | base | 0.168 [0.129, 0.205] | base |
|  |  | sim50 | 0.348 [0.295, 0.397] | +0.050 [+0.009, +0.091] | 0.185 [0.148, 0.226] | +0.017 [−0.023, +0.059] |
|  |  | real60_best | 0.308 [0.259, 0.357] | +0.010 [−0.002, +0.025] | 0.173 [0.135, 0.212] | +0.006 [−0.002, +0.015] |
|  |  | sim50_best | 0.345 [0.292, 0.396] | +0.047 [+0.004, +0.090] | 0.176 [0.141, 0.215] | +0.009 [−0.030, +0.047] |
| not in the list | 277 | final30 | 0.292 [0.244, 0.343] | +0.004 [−0.007, +0.016] | 0.224 [0.185, 0.262] | −0.014 [−0.044, +0.014] |
|  |  | real60 | 0.289 [0.242, 0.339] | base | 0.237 [0.195, 0.279] | base |
|  |  | sim50 | 0.313 [0.265, 0.363] | +0.024 [+0.005, +0.046] | 0.268 [0.227, 0.308] | +0.030 [−0.011, +0.071] |
|  |  | real60_best | 0.293 [0.246, 0.344] | +0.005 [+0.000, +0.011] | 0.232 [0.191, 0.274] | −0.005 [−0.015, +0.005] |
|  |  | sim50_best | 0.307 [0.260, 0.357] | +0.018 [−0.000, +0.038] | 0.256 [0.215, 0.294] | +0.018 [−0.022, +0.059] |
| not in the list, final30 never saw it | 205 | final30 | 0.167 [0.125, 0.214] | −0.000 [−0.012, +0.013] | 0.209 [0.164, 0.259] | +0.006 [−0.026, +0.038] |
|  |  | real60 | 0.167 [0.125, 0.213] | base | 0.203 [0.160, 0.250] | base |
|  |  | sim50 | 0.194 [0.148, 0.239] | +0.026 [+0.005, +0.049] | 0.276 [0.223, 0.332] | +0.072 [+0.028, +0.121] |
|  |  | real60_best | 0.174 [0.130, 0.221] | +0.006 [−0.000, +0.015] | 0.197 [0.154, 0.241] | −0.006 [−0.015, +0.001] |
|  |  | sim50_best | 0.188 [0.143, 0.233] | +0.020 [+0.000, +0.042] | 0.266 [0.214, 0.321] | +0.063 [+0.020, +0.108] |

## CASMI 2022, by the polarity of the query spectra

The simulated spectra are all [M+H]+, so the negative-only molecules are a control group.

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| positive only | 284 | final30 | 0.333 [0.286, 0.381] | +0.013 [−0.005, +0.033] | 0.206 [0.170, 0.245] | −0.018 [−0.043, +0.010] |
|  |  | real60 | 0.320 [0.272, 0.369] | base | 0.224 [0.182, 0.265] | base |
|  |  | sim50 | 0.356 [0.306, 0.405] | +0.036 [+0.011, +0.062] | 0.259 [0.217, 0.301] | +0.035 [−0.007, +0.081] |
|  |  | real60_best | 0.324 [0.276, 0.373] | +0.004 [−0.001, +0.011] | 0.220 [0.180, 0.262] | −0.004 [−0.013, +0.006] |
|  |  | sim50_best | 0.349 [0.300, 0.398] | +0.029 [+0.004, +0.055] | 0.248 [0.208, 0.290] | +0.025 [−0.017, +0.070] |
| negative only | 182 | final30 | 0.254 [0.204, 0.303] | +0.002 [−0.019, +0.023] | 0.188 [0.147, 0.232] | −0.001 [−0.033, +0.034] |
|  |  | real60 | 0.252 [0.204, 0.300] | base | 0.188 [0.148, 0.231] | base |
|  |  | sim50 | 0.285 [0.232, 0.337] | +0.033 [−0.004, +0.070] | 0.198 [0.155, 0.245] | +0.009 [−0.034, +0.053] |
|  |  | real60_best | 0.264 [0.215, 0.313] | +0.012 [−0.001, +0.025] | 0.192 [0.150, 0.236] | +0.004 [−0.004, +0.014] |
|  |  | sim50_best | 0.284 [0.232, 0.337] | +0.032 [−0.006, +0.071] | 0.187 [0.147, 0.234] | −0.002 [−0.041, +0.041] |

## The other datasets, molecules final30 never saw

final30 trained on most of the other datasets' molecules, so only the molecules it never saw compare it fairly with a new checkpoint (and the new checkpoints' own training sets decide which molecules are new to them).

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| casmi2017 | 49 | final30 | 0.476 [0.362, 0.600] | −0.013 [−0.063, +0.031] | 0.165 [0.097, 0.240] | −0.045 [−0.091, −0.004] |
|  |  | real60 | 0.489 [0.373, 0.607] | base | 0.210 [0.139, 0.287] | base |
|  |  | sim50 | 0.529 [0.416, 0.647] | +0.040 [−0.027, +0.111] | 0.204 [0.126, 0.292] | −0.006 [−0.090, +0.084] |
|  |  | real60_best | 0.494 [0.379, 0.612] | +0.005 [−0.002, +0.017] | 0.226 [0.148, 0.308] | +0.015 [−0.002, +0.040] |
|  |  | sim50_best | 0.510 [0.396, 0.629] | +0.021 [−0.039, +0.083] | 0.210 [0.128, 0.300] | −0.001 [−0.090, +0.094] |
| enveda_natural_products | 171 | final30 | 0.789 [0.734, 0.840] | −0.000 [−0.011, +0.012] | 0.272 [0.225, 0.322] | −0.037 [−0.069, −0.006] |
|  |  | real60 | 0.789 [0.735, 0.839] | base | 0.309 [0.258, 0.360] | base |
|  |  | sim50 | 0.806 [0.755, 0.856] | +0.017 [−0.010, +0.044] | 0.346 [0.294, 0.401] | +0.037 [−0.017, +0.092] |
|  |  | real60_best | 0.792 [0.737, 0.841] | +0.003 [−0.002, +0.009] | 0.321 [0.267, 0.378] | +0.012 [−0.001, +0.028] |
|  |  | sim50_best | 0.797 [0.746, 0.847] | +0.008 [−0.015, +0.032] | 0.338 [0.286, 0.394] | +0.029 [−0.027, +0.086] |
| timsbench_plant_standards | 17 | final30 | 0.824 [0.696, 0.961] | −0.010 [−0.118, +0.088] | 0.184 [0.055, 0.352] | +0.027 [−0.081, +0.153] |
|  |  | real60 | 0.833 [0.706, 0.941] | base | 0.157 [0.078, 0.240] | base |
|  |  | sim50 | 0.833 [0.706, 0.941] | +0.000 [−0.118, +0.118] | 0.185 [0.073, 0.320] | +0.028 [−0.073, +0.132] |
|  |  | real60_best | 0.833 [0.706, 0.941] | +0.000 [+0.000, +0.000] | 0.153 [0.073, 0.245] | −0.003 [−0.045, +0.037] |
|  |  | sim50_best | 0.824 [0.686, 0.941] | −0.010 [−0.118, +0.108] | 0.181 [0.074, 0.313] | +0.025 [−0.074, +0.126] |

## Definitions

- **tier 1 board-like** (`tier1_board_like`): tier 1, the query's own library twins hidden, a molecule whose structure is known only through the libraries scored 0.
- **tier 1, twins hidden** (`tier1_twins_hidden`): tier 1, the query's own library twins hidden (tier 0's promoted candidates first, then tier 1's library-off order).
- **tier 1, library off** (`tier1_library_off`): tier 1, library rule off.
- **ranker alone** (`ranker_alone`): every candidate ordered by the checkpoint's cosine alone (no prior, no formula term, no library rule); ties against the answer.
- **Paired differences**: 2,000 resamples of the molecules (seed 0), the same resamples for every checkpoint; percentiles 2.5 and 97.5.
- Strata with fewer than 10 molecules are left out. final30's exposure (`trained_on`) is final30's training set, not the new checkpoints'.
