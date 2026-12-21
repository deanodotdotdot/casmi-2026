# Ranker checkpoints on the evaluation datasets

2026-11-13. Checkpoints: sim50 (`75377ed06b3f`), sim67 (`247494853cca`), isoA (`a7dd2253f2ac`), iso10 (`892fb7416ad6`). Differences are against **sim50**, paired by molecule.
View `up_to_3_spectra`. Written by [`compare_checkpoints.py`](../../simulated_finetune/scripts/compare_checkpoints.py); every figure, with hit@25 and more strata, is in [`comparison.json`](comparison.json). MRR@25 [95 % bootstrap interval over molecules].

**Tier 1 uses the weights fitted for sim67 for every checkpoint** (a, λ and b of `pipeline/isomer_rank/weights.py`). A checkpoint whose cosines are spread differently is mis-weighted there for reasons that are not its ranking. **The ranker-alone reading** (every candidate ordered by the checkpoint's cosine only; a tie counts against the answer) **is free of that.**

## CASMI 2022, board-like (468 molecules)

The yardstick: read only, nothing fitted on it. Board-like is tier 1 with the query's own library twins hidden and a molecule known only through the libraries scored 0 (final30: 0.302 on the evaluation page).

| checkpoint | tier 1 board-like | hit@25 | − base | ranker alone | hit@25 | − base |
|---|---|---|---|---|---|---|
| sim50 | 0.328 [0.292, 0.365] | 0.660 [0.620, 0.703] | base | 0.234 [0.204, 0.264] | 0.592 [0.547, 0.635] | base |
| sim67 | 0.327 [0.292, 0.362] | 0.654 [0.613, 0.694] | −0.001 [−0.017, +0.013] | 0.233 [0.203, 0.265] | 0.583 [0.538, 0.626] | −0.001 [−0.022, +0.021] |
| isoA | 0.331 [0.296, 0.368] | 0.641 [0.598, 0.684] | +0.003 [−0.012, +0.018] | 0.203 [0.178, 0.231] | 0.573 [0.528, 0.618] | −0.031 [−0.052, −0.011] |
| iso10 | 0.322 [0.287, 0.357] | 0.650 [0.609, 0.692] | −0.006 [−0.021, +0.008] | 0.211 [0.184, 0.240] | 0.562 [0.515, 0.607] | −0.023 [−0.041, −0.005] |

## CASMI 2022, by whether the answer has a simulated spectrum

"In the list": any accepted answer key of the molecule is in `build/glacier/structures.parquet`, the structures simulated for the sim50 run. The list holds annotated structures without a library spectrum only, so the split also separates answers that final30 never saw from the rest. The last row is the control for that: molecules final30 never saw whose answer is not in the list.

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| in the list | 191 | sim50 | 0.348 [0.295, 0.397] | base | 0.185 [0.148, 0.226] | base |
|  |  | sim67 | 0.339 [0.289, 0.390] | −0.009 [−0.039, +0.022] | 0.185 [0.147, 0.226] | −0.000 [−0.034, +0.034] |
|  |  | isoA | 0.350 [0.299, 0.402] | +0.002 [−0.030, +0.035] | 0.165 [0.132, 0.200] | −0.020 [−0.051, +0.007] |
|  |  | iso10 | 0.328 [0.279, 0.376] | −0.020 [−0.047, +0.008] | 0.167 [0.132, 0.206] | −0.018 [−0.048, +0.011] |
| not in the list | 277 | sim50 | 0.314 [0.268, 0.366] | base | 0.268 [0.227, 0.308] | base |
|  |  | sim67 | 0.319 [0.271, 0.371] | +0.004 [−0.009, +0.018] | 0.266 [0.224, 0.307] | −0.002 [−0.029, +0.026] |
|  |  | isoA | 0.318 [0.271, 0.369] | +0.004 [−0.007, +0.015] | 0.229 [0.193, 0.266] | −0.038 [−0.068, −0.010] |
|  |  | iso10 | 0.318 [0.270, 0.369] | +0.004 [−0.009, +0.017] | 0.241 [0.201, 0.281] | −0.027 [−0.048, −0.005] |
| not in the list, final30 never saw it | 205 | sim50 | 0.196 [0.150, 0.242] | base | 0.276 [0.223, 0.332] | base |
|  |  | sim67 | 0.199 [0.154, 0.245] | +0.003 [−0.015, +0.020] | 0.250 [0.201, 0.301] | −0.026 [−0.059, +0.010] |
|  |  | isoA | 0.204 [0.156, 0.253] | +0.008 [−0.003, +0.019] | 0.241 [0.194, 0.291] | −0.034 [−0.066, −0.001] |
|  |  | iso10 | 0.199 [0.153, 0.246] | +0.003 [−0.013, +0.019] | 0.235 [0.187, 0.283] | −0.041 [−0.068, −0.017] |

## CASMI 2022, by whether the answer is among the new isomers

"Listed": an accepted answer key is among the PubChem-only isomers simulated for the isomer runs. "Formula listed": an answer's formula has such isomers, but the answer is not one of them. The rest: no answer's formula has any.

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| formula listed | 371 | sim50 | 0.279 [0.242, 0.316] | base | 0.217 [0.184, 0.251] | base |
|  |  | sim67 | 0.271 [0.235, 0.308] | −0.008 [−0.023, +0.008] | 0.202 [0.169, 0.234] | −0.015 [−0.037, +0.009] |
|  |  | isoA | 0.279 [0.241, 0.316] | −0.001 [−0.017, +0.015] | 0.179 [0.153, 0.207] | −0.037 [−0.059, −0.016] |
|  |  | iso10 | 0.268 [0.231, 0.306] | −0.011 [−0.025, +0.004] | 0.193 [0.164, 0.225] | −0.024 [−0.043, −0.005] |
| neither | 90 | sim50 | 0.550 [0.461, 0.639] | base | 0.305 [0.232, 0.381] | base |
|  |  | sim67 | 0.574 [0.486, 0.658] | +0.023 [−0.015, +0.062] | 0.342 [0.267, 0.423] | +0.037 [−0.020, +0.094] |
|  |  | isoA | 0.569 [0.479, 0.654] | +0.018 [−0.019, +0.056] | 0.296 [0.224, 0.370] | −0.009 [−0.066, +0.048] |
|  |  | iso10 | 0.563 [0.474, 0.647] | +0.013 [−0.025, +0.051] | 0.282 [0.213, 0.353] | −0.023 [−0.073, +0.025] |

## CASMI 2022, by the polarity of the query spectra

The simulated spectra are all [M+H]+, so the negative-only molecules are a control group.

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| positive only | 284 | sim50 | 0.357 [0.306, 0.406] | base | 0.259 [0.217, 0.301] | base |
|  |  | sim67 | 0.373 [0.322, 0.422] | +0.016 [−0.002, +0.032] | 0.269 [0.229, 0.311] | +0.010 [−0.020, +0.038] |
|  |  | isoA | 0.369 [0.320, 0.419] | +0.012 [−0.006, +0.031] | 0.225 [0.190, 0.263] | −0.034 [−0.061, −0.007] |
|  |  | iso10 | 0.362 [0.312, 0.410] | +0.004 [−0.013, +0.022] | 0.240 [0.203, 0.279] | −0.019 [−0.045, +0.006] |
| negative only | 182 | sim50 | 0.285 [0.232, 0.338] | base | 0.198 [0.155, 0.245] | base |
|  |  | sim67 | 0.256 [0.209, 0.306] | −0.029 [−0.056, −0.003] | 0.177 [0.136, 0.222] | −0.021 [−0.057, +0.016] |
|  |  | isoA | 0.273 [0.223, 0.326] | −0.012 [−0.037, +0.011] | 0.169 [0.131, 0.212] | −0.028 [−0.061, +0.004] |
|  |  | iso10 | 0.263 [0.215, 0.314] | −0.022 [−0.047, +0.001] | 0.169 [0.129, 0.214] | −0.029 [−0.054, −0.005] |

## The other datasets, molecules final30 never saw

final30 trained on most of the other datasets' molecules, so only the molecules it never saw compare it fairly with a new checkpoint (and the new checkpoints' own training sets decide which molecules are new to them).

| | molecules | checkpoint | tier 1 board-like | − base | ranker alone | − base |
|---|---|---|---|---|---|---|
| casmi2017 | 49 | sim50 | 0.530 [0.417, 0.648] | base | 0.204 [0.126, 0.292] | base |
|  |  | sim67 | 0.489 [0.376, 0.604] | −0.040 [−0.089, −0.004] | 0.204 [0.128, 0.284] | −0.000 [−0.047, +0.041] |
|  |  | isoA | 0.536 [0.418, 0.656] | +0.006 [−0.035, +0.052] | 0.216 [0.130, 0.306] | +0.012 [−0.028, +0.065] |
|  |  | iso10 | 0.547 [0.427, 0.667] | +0.017 [−0.034, +0.070] | 0.250 [0.151, 0.352] | +0.046 [−0.010, +0.112] |
| enveda_natural_products | 171 | sim50 | 0.808 [0.757, 0.858] | base | 0.346 [0.294, 0.401] | base |
|  |  | sim67 | 0.798 [0.746, 0.847] | −0.010 [−0.033, +0.009] | 0.357 [0.305, 0.413] | +0.010 [−0.036, +0.053] |
|  |  | isoA | 0.786 [0.733, 0.835] | −0.022 [−0.043, −0.004] | 0.285 [0.236, 0.333] | −0.061 [−0.105, −0.021] |
|  |  | iso10 | 0.800 [0.748, 0.849] | −0.008 [−0.027, +0.008] | 0.339 [0.287, 0.395] | −0.007 [−0.050, +0.032] |
| timsbench_plant_standards | 17 | sim50 | 0.863 [0.735, 0.971] | base | 0.185 [0.073, 0.320] | base |
|  |  | sim67 | 0.882 [0.793, 0.971] | +0.020 [−0.069, +0.098] | 0.232 [0.104, 0.391] | +0.048 [−0.021, +0.128] |
|  |  | isoA | 0.897 [0.779, 1.000] | +0.034 [−0.078, +0.167] | 0.281 [0.127, 0.473] | +0.097 [−0.019, +0.257] |
|  |  | iso10 | 0.843 [0.726, 0.941] | −0.020 [−0.118, +0.088] | 0.294 [0.126, 0.486] | +0.110 [+0.013, +0.223] |

## Definitions

- **tier 1 board-like** (`tier1_board_like`): tier 1, the query's own library twins hidden, a molecule whose structure is known only through the libraries scored 0.
- **tier 1, twins hidden** (`tier1_twins_hidden`): tier 1, the query's own library twins hidden (tier 0's promoted candidates first, then tier 1's library-off order).
- **tier 1, library off** (`tier1_library_off`): tier 1, library rule off.
- **ranker alone** (`ranker_alone`): every candidate ordered by the checkpoint's cosine alone (no prior, no formula term, no library rule); ties against the answer.
- **Paired differences**: 2,000 resamples of the molecules (seed 0), the same resamples for every checkpoint; percentiles 2.5 and 97.5.
- Strata with fewer than 10 molecules are left out. final30's exposure (`trained_on`) is final30's training set, not the new checkpoints'.
