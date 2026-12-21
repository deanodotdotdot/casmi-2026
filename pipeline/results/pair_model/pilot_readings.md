# The pair model's pilot: the readings

Written by [`scripts/pilot_readings.py`](scripts/pilot_readings.py) from `pilot_readings.json`; do not edit it by hand. The readings and the rule are those of [the design](../../docs/pair-model.md), section 6, "The pilot", made exact in the script's docstring before the run. Never-seen molecules: the usable development molecules (folds 0 to 4) that the ranker never saw. Differences paired by molecule; 95 % intervals from 2,000 bootstrap draws of answers (a cluster is one answer). MRR@25.

**The verdict: stop: the design is closed unless the user decides otherwise.**

The quantities the rule used (the natural products): reading 1 -0.082 [-0.110, -0.053]; reading 2 -0.024 [-0.040, -0.008]; the twin against a random order +0.055 [+0.038, +0.072]; the pair model's margin over GLACIER minus the twin's over a random order -0.136 [-0.170, -0.105]. Conditions: reading 1 above zero with its interval no, reading 2 not below zero no, twin above a random order yes, pair beats glacier by more than the twin beats random no, reading 1 below zero with its interval yes.

**Which GLACIER cosine each reading uses.** Reading 1, reading 3, reading 4's margin and the cut lists: `glacier_mh`, GLACIER's cosine over the [M+H]+ spectra the model reads. Reading 2 and the cascade: the saved term, `simulated` = c × `raw_glacier` (every spectrum of GLACIER's family). Reading 1 against `raw_glacier`: for information.

w matched to GLACIER's term: 0.6079; w' matched to the ranker's cosine and GLACIER's terms (the cascade): 0.9651. Molecules without a comparable [M+H]+ spectrum (`glacier_mh` 0): 3.

| reading | the natural products | GNPS timsTOF stress |
|---|---|---|
| molecules / distinct answers | 662 / 583 | 1,923 / 1,923 |
| 1. pair − GLACIER's [M+H]+ cosine, within the answer's formula | -0.082 [-0.110, -0.053] | -0.135 [-0.152, -0.119] |
| … MRR@25 by pair / by GLACIER's [M+H]+ cosine | 0.353 / 0.435 | 0.419 / 0.554 |
| … for information: pair − raw_glacier (every spectrum of the family) | -0.062 [-0.091, -0.033] | -0.135 [-0.152, -0.119] |
| 2. w × pair in place of GLACIER's term, over the shortlist | -0.024 [-0.040, -0.008] | -0.049 [-0.059, -0.039] |
| … MRR@25 with it / the saved score | 0.731 / 0.755 | 0.686 / 0.734 |
| 4. the twin − a random order, within the answer's formula | +0.055 [+0.038, +0.072] | +0.044 [+0.034, +0.054] |
| … over the shortlist (not a candidate-alone measure: the twin reads the query's precursor row, so the mass error can decide between formulas) | +0.062 [+0.046, +0.079] | +0.040 [+0.032, +0.049] |
| … the twin's number: annotated − other rivals | +0.547 [+0.453, +0.643] | +0.544 [+0.469, +0.619] |
| … the pair model − the twin, within the answer's formula | +0.238 [+0.209, +0.265] | +0.281 [+0.265, +0.298] |
| … (pair − GLACIER) − (twin − random), the rule's margin | -0.136 [-0.170, -0.105] | -0.179 [-0.197, -0.161] |
| 5. the cascade (prior + w' × pair + fragment + analogue) − the full score | -0.071 [-0.097, -0.045] | -0.122 [-0.138, -0.107] |
| … pair alone − the full score | -0.404 [-0.435, -0.371] | -0.348 [-0.366, -0.330] |
| … reading 1 on the molecules GLACIER never saw | +0.019 [-0.060, +0.099] (61) | -0.159 [-0.179, -0.136] (1334) |
| … reading 2 on the molecules GLACIER never saw | -0.048 [-0.127, +0.026] | -0.063 [-0.077, -0.048] |
| … reading 1, answer's formula not a training formula | -0.081 [-0.117, -0.046] (359) | -0.141 [-0.160, -0.122] (1610) |
| … reading 2, answer's formula not a training formula | -0.027 [-0.050, -0.005] | -0.052 [-0.064, -0.041] |

**What the training saw** (for information, not in the verdict). Within the answer's formula: the rivals that a training molecule could draw, and those that are training answers; reading 1 and the twin again on lists cut to the answer and the rivals that are neither; the mean number of the rivals drawn in training (or of the training answers) minus that of the other rivals, per molecule.

| | the natural products | GNPS timsTOF stress |
|---|---|---|
| rivals: drawn in training / training answers / neither | 16,949 / 438 / 39,625 | 8,646 / 175 / 126,239 |
| reading 1 on the cut lists | -0.079 [-0.107, -0.051] | -0.130 [-0.147, -0.114] |
| the twin − a random order on the cut lists | +0.086 [+0.067, +0.107] | +0.050 [+0.040, +0.061] |
| pair: drawn − other rivals | -0.034 [-0.325, +0.256] | -1.110 [-1.453, -0.769] |
| twin: drawn − other rivals | +0.315 [+0.185, +0.452] | +0.432 [+0.277, +0.593] |
| pair: training answers − other rivals | +1.984 [+1.500, +2.488] | +0.791 [-0.139, +1.745] |
| twin: training answers − other rivals | +3.273 [+2.912, +3.638] | +6.384 [+5.820, +6.991] |

**Reading 3, memory.** Reading 1's measure (pair − GLACIER's [M+H]+ cosine within the answer's formula) on the memory sample (training molecules) beside the never-seen molecules; and the mean within-formula Spearman correlation with the ranker's cosine, of `pair` minus that of GLACIER's [M+H]+ cosine.

| dataset | memory sample | never seen |
|---|---|---|
| Public natural products | +0.171 [+0.117, +0.224] | -0.081 [-0.111, -0.050] |
| GNPS timsTOF stress | +0.174 [+0.128, +0.224] | -0.135 [-0.152, -0.119] |

| population | correlation with the ranker's cosine: pair − GLACIER (memory sample) | (never seen) |
|---|---|---|
| the natural products | +0.024 [-0.009, +0.054] | -0.007 [-0.022, +0.010] |
| GNPS timsTOF stress | +0.064 [+0.037, +0.095] | -0.012 [-0.022, -0.001] |

**The training curves** (per pass: mean loss, share of groups with the answer first).

| run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pair model | 1.934 / 0.36 | 1.766 / 0.42 | 1.364 / 0.53 | 1.168 / 0.60 | 1.005 / 0.64 | 0.891 / 0.68 | 0.792 / 0.71 | 0.696 / 0.75 | 0.626 / 0.77 | 0.592 / 0.78 | 0.553 / 0.79 | 0.535 / 0.79 |
| twin | 2.618 / 0.12 | 2.564 / 0.15 | 2.388 / 0.21 | 2.215 / 0.27 | 2.008 / 0.34 | 1.773 / 0.42 | 1.552 / 0.48 | 1.324 / 0.56 | 1.135 / 0.62 | 1.008 / 0.66 | 0.939 / 0.68 | 0.902 / 0.69 |

Numbers: {"pair": {"candidates": 307534, "without_a_number": 0, "answers_without_a_number": 0}, "twin": {"candidates": 307534, "without_a_number": 0, "answers_without_a_number": 0}}.
