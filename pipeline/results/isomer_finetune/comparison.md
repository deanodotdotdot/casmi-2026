# Ranker checkpoints on the evaluation datasets

2026-11-13. Checkpoints: sim50 (`75377ed06b3f`), sim67 (`247494853cca`), isoA (`a7dd2253f2ac`), isoB (`d861698479fd`). Differences are against **sim50**, paired by molecule.
View `up_to_3_spectra`. Written by [`compare_checkpoints.py`](../simulated_finetune/scripts/compare_checkpoints.py); every figure, with hit@25 and more strata, is in [`comparison.json`](comparison.json). MRR@25 [95 % bootstrap interval over molecules].

**Tier 1 uses the weights fitted for sim67 for every checkpoint** (a, λ and b of `pipeline/isomer_rank/weights.py`). A checkpoint whose cosines are spread differently is mis-weighted there for reasons that are not its ranking. **The ranker-alone reading** (every candidate ordered by the checkpoint's cosine only; a tie counts against the answer) **is free of that.**

## CASMI 2022, board-like (468 molecules)

The yardstick: read only, nothing fitted on it. Board-like is tier 1 with the query's own library twins hidden and a molecule known only through the libraries scored 0 (final30: 0.302 on the evaluation page).

| checkpoint | tier 1 board-like | hit@25 | − base | ranker alone | hit@25 | − base |
|---|---|---|---|---|---|---|
| sim50 | 0.328 [0.292, 0.365] | 0.660 [0.620, 0.703] | base | 0.234 [0.204, 0.264] | 0.592 [0.547, 0.635] | base |
| sim67 | 0.327 [0.292, 0.362] | 0.654 [0.613, 0.694] | −0.001 [−0.017, +0.013] | 0.233 [0.203, 0.265] | 0.583 [0.538, 0.626] | −0.001 [−0.022, +0.021] |
| isoA | 0.331 [0.296, 0.368] | 0.641 [0.598, 0.684] | +0.003 [−0.012, +0.018] | 0.203 [0.178, 0.231] | 0.573 [0.528, 0.618] | −0.031 [−0.052, −0.011] |
| isoB | 0.327 [0.292, 0.362] | 0.647 [0.605, 0.690] | −0.002 [−0.018, +0.014] | 0.213 [0.184, 0.241] | 0.575 [0.530, 0.620] | −0.021 [−0.043, +0.001] |

## CASMI 2022, by whether the answer has a simulated spectrum

"In the list": any accepted answer key of the molecule is in `build/glacier/structures.parquet`, the structures simulated for the sim50 run. The list holds annotated structures without a library spectrum only, so the split also separates answers that final30 never saw from the rest. The last row is the control for that: molecules final30 never saw whose answer is not in the list.

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| in the list | 191 | sim50 | 0.348 [0.295, 0.397] | base | 0.185 [0.148, 0.226] | base |
|  |  | sim67 | 0.339 [0.289, 0.390] | −0.009 [−0.039, +0.022] | 0.185 [0.147, 0.226] | −0.000 [−0.034, +0.034] |
|  |  | isoA | 0.350 [0.299, 0.402] | +0.002 [−0.030, +0.035] | 0.165 [0.132, 0.200] | −0.020 [−0.051, +0.007] |
|  |  | isoB | 0.337 [0.287, 0.385] | −0.011 [−0.044, +0.025] | 0.164 [0.130, 0.201] | −0.022 [−0.056, +0.011] |
| not in the list | 277 | sim50 | 0.314 [0.268, 0.366] | base | 0.268 [0.227, 0.308] | base |
|  |  | sim67 | 0.319 [0.271, 0.371] | +0.004 [−0.009, +0.018] | 0.266 [0.224, 0.307] | −0.002 [−0.029, +0.026] |
|  |  | isoA | 0.318 [0.271, 0.369] | +0.004 [−0.007, +0.015] | 0.229 [0.193, 0.266] | −0.038 [−0.068, −0.010] |
|  |  | isoB | 0.319 [0.271, 0.370] | +0.005 [−0.010, +0.020] | 0.247 [0.205, 0.288] | −0.021 [−0.050, +0.008] |
| not in the list, final30 never saw it | 205 | sim50 | 0.196 [0.150, 0.242] | base | 0.276 [0.223, 0.332] | base |
|  |  | sim67 | 0.199 [0.154, 0.245] | +0.003 [−0.015, +0.020] | 0.250 [0.201, 0.301] | −0.026 [−0.059, +0.010] |
|  |  | isoA | 0.204 [0.156, 0.253] | +0.008 [−0.003, +0.019] | 0.241 [0.194, 0.291] | −0.034 [−0.066, −0.001] |
|  |  | isoB | 0.202 [0.156, 0.249] | +0.006 [−0.012, +0.024] | 0.259 [0.209, 0.312] | −0.016 [−0.048, +0.017] |

## CASMI 2022, by whether the answer is among the new isomers

"Listed": an accepted answer key is among the PubChem-only isomers simulated for the isomer runs. "Formula listed": an answer's formula has such isomers, but the answer is not one of them. The rest: no answer's formula has any.

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| listed | 80 | sim50 | 0.144 [0.092, 0.201] | base | 0.298 [0.221, 0.383] | base |
|  |  | sim67 | 0.148 [0.098, 0.202] | +0.004 [−0.019, +0.022] | 0.319 [0.238, 0.407] | +0.021 [−0.028, +0.072] |
|  |  | isoA | 0.144 [0.090, 0.199] | −0.000 [−0.012, +0.011] | 0.280 [0.206, 0.358] | −0.018 [−0.071, +0.037] |
|  |  | isoB | 0.160 [0.103, 0.222] | +0.016 [−0.013, +0.051] | 0.314 [0.229, 0.396] | +0.016 [−0.050, +0.083] |
| formula listed | 330 | sim50 | 0.320 [0.278, 0.359] | base | 0.203 [0.171, 0.236] | base |
|  |  | sim67 | 0.314 [0.273, 0.355] | −0.006 [−0.024, +0.012] | 0.191 [0.159, 0.225] | −0.011 [−0.037, +0.015] |
|  |  | isoA | 0.320 [0.278, 0.363] | +0.000 [−0.019, +0.019] | 0.168 [0.140, 0.197] | −0.035 [−0.058, −0.013] |
|  |  | isoB | 0.315 [0.273, 0.358] | −0.005 [−0.026, +0.015] | 0.179 [0.148, 0.210] | −0.024 [−0.049, −0.001] |
| neither | 58 | sim50 | 0.629 [0.514, 0.738] | base | 0.326 [0.228, 0.429] | base |
|  |  | sim67 | 0.647 [0.531, 0.756] | +0.018 [−0.028, +0.064] | 0.349 [0.252, 0.453] | +0.023 [−0.045, +0.092] |
|  |  | isoA | 0.652 [0.533, 0.764] | +0.022 [−0.014, +0.061] | 0.297 [0.203, 0.401] | −0.028 [−0.094, +0.036] |
|  |  | isoB | 0.621 [0.505, 0.729] | −0.008 [−0.060, +0.042] | 0.270 [0.183, 0.361] | −0.056 [−0.124, +0.007] |

## CASMI 2022, by the polarity of the query spectra

The simulated spectra are all [M+H]+, so the negative-only molecules are a control group.

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| positive only | 284 | sim50 | 0.357 [0.306, 0.406] | base | 0.259 [0.217, 0.301] | base |
|  |  | sim67 | 0.373 [0.322, 0.422] | +0.016 [−0.002, +0.032] | 0.269 [0.229, 0.311] | +0.010 [−0.020, +0.038] |
|  |  | isoA | 0.369 [0.320, 0.419] | +0.012 [−0.006, +0.031] | 0.225 [0.190, 0.263] | −0.034 [−0.061, −0.007] |
|  |  | isoB | 0.365 [0.316, 0.414] | +0.008 [−0.011, +0.027] | 0.249 [0.208, 0.290] | −0.010 [−0.042, +0.017] |
| negative only | 182 | sim50 | 0.285 [0.232, 0.338] | base | 0.198 [0.155, 0.245] | base |
|  |  | sim67 | 0.256 [0.209, 0.306] | −0.029 [−0.056, −0.003] | 0.177 [0.136, 0.222] | −0.021 [−0.057, +0.016] |
|  |  | isoA | 0.273 [0.223, 0.326] | −0.012 [−0.037, +0.011] | 0.169 [0.131, 0.212] | −0.028 [−0.061, +0.004] |
|  |  | isoB | 0.268 [0.216, 0.319] | −0.017 [−0.048, +0.014] | 0.160 [0.121, 0.200] | −0.038 [−0.074, −0.004] |

## The other datasets, molecules final30 never saw

final30 trained on most of the other datasets' molecules, so only the molecules it never saw compare it fairly with a new checkpoint (and the new checkpoints' own training sets decide which molecules are new to them).

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| casmi2017 | 49 | sim50 | 0.530 [0.417, 0.648] | base | 0.204 [0.126, 0.292] | base |
|  |  | sim67 | 0.489 [0.376, 0.604] | −0.040 [−0.089, −0.004] | 0.204 [0.128, 0.284] | −0.000 [−0.047, +0.041] |
|  |  | isoA | 0.536 [0.418, 0.656] | +0.006 [−0.035, +0.052] | 0.216 [0.130, 0.306] | +0.012 [−0.028, +0.065] |
|  |  | isoB | 0.532 [0.416, 0.655] | +0.003 [−0.051, +0.054] | 0.271 [0.165, 0.375] | +0.067 [+0.013, +0.128] |
| enveda_natural_products | 171 | sim50 | 0.808 [0.757, 0.858] | base | 0.346 [0.294, 0.401] | base |
|  |  | sim67 | 0.798 [0.746, 0.847] | −0.010 [−0.033, +0.009] | 0.357 [0.305, 0.413] | +0.010 [−0.036, +0.053] |
|  |  | isoA | 0.786 [0.733, 0.835] | −0.022 [−0.043, −0.004] | 0.285 [0.236, 0.333] | −0.061 [−0.105, −0.021] |
|  |  | isoB | 0.789 [0.735, 0.840] | −0.019 [−0.041, +0.001] | 0.300 [0.252, 0.348] | −0.046 [−0.089, −0.009] |
| timsbench_plant_standards | 17 | sim50 | 0.863 [0.735, 0.971] | base | 0.185 [0.073, 0.320] | base |
|  |  | sim67 | 0.882 [0.793, 0.971] | +0.020 [−0.069, +0.098] | 0.232 [0.104, 0.391] | +0.048 [−0.021, +0.128] |
|  |  | isoA | 0.897 [0.779, 1.000] | +0.034 [−0.078, +0.167] | 0.281 [0.127, 0.473] | +0.097 [−0.019, +0.257] |
|  |  | isoB | 0.816 [0.671, 0.941] | −0.047 [−0.123, +0.000] | 0.166 [0.064, 0.299] | −0.019 [−0.057, +0.014] |

## Definitions

- **tier 1 board-like** (`tier1_board_like`): tier 1, the query's own library twins hidden, a molecule whose structure is known only through the libraries scored 0.
- **tier 1, twins hidden** (`tier1_twins_hidden`): tier 1, the query's own library twins hidden (tier 0's promoted candidates first, then tier 1's library-off order).
- **tier 1, library off** (`tier1_library_off`): tier 1, library rule off.
- **ranker alone** (`ranker_alone`): every candidate ordered by the checkpoint's cosine alone (no prior, no formula term, no library rule); ties against the answer.
- **Paired differences**: 2,000 resamples of the molecules (seed 0), the same resamples for every checkpoint; percentiles 2.5 and 97.5.
- Strata with fewer than 10 molecules are left out. final30's exposure (`trained_on`) is final30's training set, not the new checkpoints'.
