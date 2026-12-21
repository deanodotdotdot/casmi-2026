# Why the pair model's pilot read worse than GLACIER's cosine: a study of its scores (22 November 2026)

Written by [`scripts/pilot_diagnosis.py`](scripts/pilot_diagnosis.py) from [`pilot_diagnosis.json`](pilot_diagnosis.json); do not edit it by hand. **A study made after the result: nothing here was fixed before the run, and the pilot's readings and verdict are [pilot_readings.md](pilot_readings.md)'s.** [The post-mortem](pilot_post_mortem.md) says what the numbers mean. Development folds 0 to 4; the external check is not read. Everything is among the candidates of the answer's formula unless a part says otherwise. "GLACIER's cosine" is the stage's cosine over the [M+H]+ spectra that the model reads. MRR@25; differences paired by molecule; 95 % intervals from 2,000 bootstrap draws of answers.

## A. The three orders

| molecules | n | a random order | GLACIER's cosine | the pair model | the twin | pair − GLACIER | pair − twin | answer first: GLACIER / pair / twin |
|---|---:|---:|---:|---:|---:|---|---|---|
| the natural products / never seen | 662 | 0.061 | 0.435 | 0.353 | 0.116 | -0.082 [-0.110, -0.053] | +0.238 [+0.209, +0.265] | 29 % / 21 % / 4 % |
| the natural products / memory sample | 250 | 0.101 | 0.452 | 0.623 | 0.497 | +0.171 [+0.117, +0.224] | +0.126 [+0.076, +0.176] | 32 % / 44 % / 34 % |
| GNPS timsTOF stress / never seen | 1,923 | 0.094 | 0.554 | 0.419 | 0.138 | -0.135 [-0.152, -0.119] | +0.281 [+0.265, +0.298] | 39 % / 25 % / 6 % |
| GNPS timsTOF stress / memory sample | 250 | 0.128 | 0.604 | 0.779 | 0.681 | +0.174 [+0.128, +0.224] | +0.097 [+0.053, +0.144] | 42 % / 66 % / 54 % |

How often the pair model places the answer better or worse than GLACIER's cosine does, and the first places the two share:

| molecules | better | worse | the same | first by both | first by GLACIER's cosine only | first by the pair model only | first by neither |
|---|---:|---:|---:|---:|---:|---:|---:|
| the natural products / never seen | 189 | 301 | 172 | 95 | 96 | 43 | 428 |
| the natural products / memory sample | 134 | 47 | 69 | 52 | 28 | 57 | 113 |
| GNPS timsTOF stress / never seen | 420 | 947 | 556 | 347 | 409 | 141 | 1,026 |
| GNPS timsTOF stress / memory sample | 110 | 35 | 105 | 86 | 20 | 78 | 66 |

## B. By dataset (never seen)

| dataset | n | a random order | GLACIER's cosine | the pair model | the twin | pair − GLACIER |
|---|---:|---:|---:|---:|---:|---|
| Enveda natural products | 130 | 0.050 | 0.506 | 0.416 | 0.103 | -0.089 [-0.154, -0.021] |
| GNPS timsTOF stress | 1,923 | 0.094 | 0.554 | 0.419 | 0.138 | -0.135 [-0.152, -0.119] |
| Public natural products | 515 | 0.065 | 0.418 | 0.337 | 0.120 | -0.081 [-0.111, -0.050] |
| TIMS Bench plant standards | 17 | 0.043 | 0.397 | 0.352 | 0.081 | -0.046 [-0.166, +0.079] |

## C. How far the orders agree

The mean over molecules of the Spearman correlation between two orders.

| molecules | the pair model ~ GLACIER's cosine | the pair model ~ the twin | GLACIER's cosine ~ the twin |
|---|---:|---:|---:|
| the natural products / never seen | 0.534 | 0.300 | 0.118 |
| the natural products / memory sample | 0.490 | 0.457 | 0.231 |
| GNPS timsTOF stress / never seen | 0.430 | 0.237 | 0.035 |
| GNPS timsTOF stress / memory sample | 0.575 | 0.472 | 0.310 |

The mean standard score (within a molecule's candidates of the answer's formula) of the answer, of the annotated rivals and of the other rivals:

| molecules | order | the answer | annotated rivals | other rivals |
|---|---|---:|---:|---:|
| the natural products / never seen | GLACIER's cosine | +1.86 | -0.08 | +0.02 |
| the natural products / never seen | the pair model | +1.39 | -0.03 | -0.00 |
| the natural products / never seen | the twin | +0.54 | +0.10 | -0.08 |
| the natural products / memory sample | GLACIER's cosine | +1.74 | -0.04 | -0.01 |
| the natural products / memory sample | the pair model | +1.98 | +0.02 | -0.07 |
| the natural products / memory sample | the twin | +1.75 | +0.11 | -0.14 |
| GNPS timsTOF stress / never seen | GLACIER's cosine | +2.33 | -0.20 | +0.01 |
| GNPS timsTOF stress / never seen | the pair model | +1.50 | -0.15 | +0.01 |
| GNPS timsTOF stress / never seen | the twin | +0.34 | +0.16 | -0.04 |
| GNPS timsTOF stress / memory sample | GLACIER's cosine | +2.41 | -0.44 | +0.01 |
| GNPS timsTOF stress / memory sample | the pair model | +2.16 | -0.44 | +0.02 |
| GNPS timsTOF stress / memory sample | the twin | +2.06 | -0.06 | -0.03 |

## D. Sums

z is the standard score within a molecule's candidates of the answer's formula. **No k was chosen before the result**; every k is given.

| molecules | the order | MRR@25 | the difference |
|---|---|---:|---|
| the natural products / never seen | z(GLACIER) + 0.25 z(pair), against GLACIER's cosine | 0.456 | +0.021 [+0.007, +0.034] |
| the natural products / never seen | z(GLACIER) + 0.5 z(pair), against GLACIER's cosine | 0.455 | +0.020 [+0.004, +0.037] |
| the natural products / never seen | z(GLACIER) + 1.0 z(pair), against GLACIER's cosine | 0.444 | +0.009 [-0.012, +0.028] |
| the natural products / never seen | z(GLACIER) + 2.0 z(pair), against GLACIER's cosine | 0.428 | -0.007 [-0.031, +0.017] |
| the natural products / never seen | z(pair) - 0.5 z(twin), against the pair model | 0.246 | -0.107 [-0.133, -0.083] |
| the natural products / never seen | z(pair) - 1.0 z(twin), against the pair model | 0.143 | -0.210 [-0.240, -0.181] |
| the natural products / memory sample | z(GLACIER) + 0.25 z(pair), against GLACIER's cosine | 0.506 | +0.054 [+0.031, +0.078] |
| the natural products / memory sample | z(GLACIER) + 0.5 z(pair), against GLACIER's cosine | 0.555 | +0.103 [+0.072, +0.136] |
| the natural products / memory sample | z(GLACIER) + 1.0 z(pair), against GLACIER's cosine | 0.609 | +0.157 [+0.117, +0.198] |
| the natural products / memory sample | z(GLACIER) + 2.0 z(pair), against GLACIER's cosine | 0.648 | +0.197 [+0.149, +0.245] |
| the natural products / memory sample | z(pair) - 0.5 z(twin), against the pair model | 0.323 | -0.299 [-0.340, -0.256] |
| the natural products / memory sample | z(pair) - 1.0 z(twin), against the pair model | 0.099 | -0.524 [-0.567, -0.480] |
| GNPS timsTOF stress / never seen | z(GLACIER) + 0.25 z(pair), against GLACIER's cosine | 0.563 | +0.009 [+0.002, +0.015] |
| GNPS timsTOF stress / never seen | z(GLACIER) + 0.5 z(pair), against GLACIER's cosine | 0.568 | +0.014 [+0.004, +0.023] |
| GNPS timsTOF stress / never seen | z(GLACIER) + 1.0 z(pair), against GLACIER's cosine | 0.559 | +0.005 [-0.007, +0.016] |
| GNPS timsTOF stress / never seen | z(GLACIER) + 2.0 z(pair), against GLACIER's cosine | 0.539 | -0.015 [-0.029, -0.002] |
| GNPS timsTOF stress / never seen | z(pair) - 0.5 z(twin), against the pair model | 0.352 | -0.067 [-0.081, -0.054] |
| GNPS timsTOF stress / never seen | z(pair) - 1.0 z(twin), against the pair model | 0.244 | -0.175 [-0.192, -0.158] |
| GNPS timsTOF stress / memory sample | z(GLACIER) + 0.25 z(pair), against GLACIER's cosine | 0.647 | +0.043 [+0.022, +0.066] |
| GNPS timsTOF stress / memory sample | z(GLACIER) + 0.5 z(pair), against GLACIER's cosine | 0.676 | +0.071 [+0.044, +0.100] |
| GNPS timsTOF stress / memory sample | z(GLACIER) + 1.0 z(pair), against GLACIER's cosine | 0.707 | +0.103 [+0.071, +0.138] |
| GNPS timsTOF stress / memory sample | z(GLACIER) + 2.0 z(pair), against GLACIER's cosine | 0.748 | +0.144 [+0.106, +0.184] |
| GNPS timsTOF stress / memory sample | z(pair) - 0.5 z(twin), against the pair model | 0.339 | -0.439 [-0.483, -0.398] |
| GNPS timsTOF stress / memory sample | z(pair) - 1.0 z(twin), against the pair model | 0.108 | -0.671 [-0.712, -0.628] |

## E. Where the pair model loses (never seen)

MRR@25 by GLACIER's cosine / by the pair model / by the twin, in each quarter of the molecules.

**the natural products**

| by | part 1 | part 2 | part 3 | part 4 |
|---|---|---|---|---|
| the answer's GLACIER cosine | 0 to 0.374 (n=166): 0.19 / 0.17 / 0.12 | 0.374 to 0.57 (n=165): 0.43 / 0.29 / 0.10 | 0.57 to 0.746 (n=165): 0.51 / 0.46 / 0.13 | 0.746 to 0.956 (n=166): 0.61 / 0.50 / 0.11 |
| candidates of the answer's formula | 1 to 92 (n=165): 0.48 / 0.44 / 0.20 | 92 to 100 (n=497): 0.42 / 0.32 / 0.09 |  |  |
| precursor m/z | 162 to 275 (n=166): 0.47 / 0.30 / 0.12 | 275 to 341 (n=165): 0.44 / 0.38 / 0.08 | 341 to 451 (n=165): 0.44 / 0.34 / 0.09 | 451 to 1.11e+03 (n=166): 0.40 / 0.39 / 0.17 |
| measured peaks (mean over the spectra) | 1 to 28 (n=165): 0.42 / 0.35 / 0.14 | 28 to 62.7 (n=166): 0.47 / 0.36 / 0.07 | 62.7 to 100 (n=331): 0.42 / 0.35 / 0.13 |  |
| [M+H]+ spectra | 1 to 2 (n=464): 0.42 / 0.34 / 0.11 | 2 to 3 (n=198): 0.47 / 0.39 / 0.13 |  |  |

**GNPS timsTOF stress**

| by | part 1 | part 2 | part 3 | part 4 |
|---|---|---|---|---|
| the answer's GLACIER cosine | 0 to 0.379 (n=481): 0.35 / 0.27 / 0.14 | 0.379 to 0.543 (n=480): 0.51 / 0.39 / 0.12 | 0.543 to 0.687 (n=481): 0.66 / 0.45 / 0.13 | 0.687 to 0.95 (n=481): 0.69 / 0.57 / 0.16 |
| candidates of the answer's formula | 1 to 43.5 (n=481): 0.68 / 0.57 / 0.28 | 43.5 to 88 (n=473): 0.54 / 0.41 / 0.10 | 88 to 100 (n=969): 0.50 / 0.35 / 0.08 |  |
| precursor m/z | 159 to 348 (n=481): 0.51 / 0.43 / 0.11 | 348 to 438 (n=480): 0.57 / 0.48 / 0.15 | 438 to 503 (n=481): 0.56 / 0.37 / 0.13 | 503 to 841 (n=481): 0.58 / 0.40 / 0.15 |
| measured peaks (mean over the spectra) | 1 to 29.7 (n=478): 0.51 / 0.43 / 0.18 | 29.7 to 57 (n=476): 0.58 / 0.48 / 0.15 | 57 to 98 (n=484): 0.57 / 0.42 / 0.11 | 98 to 100 (n=485): 0.56 / 0.34 / 0.10 |
| [M+H]+ spectra | 1 to 3 (n=1923): 0.55 / 0.42 / 0.14 |  |  |  |

## F. The loss on groups of 16, as in training (the whole shortlist)

The answer and 15 rivals drawn evenly from the shortlisted rivals of each [M+H]+ spectrum (20 draws, seed 0): the mean softmax cross-entropy, and the share of groups with the answer first. A model that knows nothing gives 2.773 and 6 %.

| model | molecules | spectra | loss | answer first |
|---|---|---:|---:|---:|
| the pair model | the natural products / never seen | 935 | 1.714 | 47 % |
| the pair model | the natural products / memory sample | 344 | 0.578 | 79 % |
| the pair model | GNPS timsTOF stress / never seen | 3,312 | 1.619 | 53 % |
| the pair model | GNPS timsTOF stress / memory sample | 469 | 0.274 | 90 % |
| the twin | the natural products / never seen | 935 | 3.284 | 16 % |
| the twin | the natural products / memory sample | 344 | 0.958 | 70 % |
| the twin | GNPS timsTOF stress / never seen | 3,312 | 4.303 | 13 % |
| the twin | GNPS timsTOF stress / memory sample | 469 | 0.524 | 83 % |

The last pass of training, for comparison (with dropout and the drawn precursor errors): the pair model: loss 0.535, answer first 79 %; the twin: loss 0.902, answer first 69 %.

## G. A cosine over the model's own rows (never seen)

The matched-peak cosine computed from the 100 measured and the 100 simulated rows that the model reads, pooled over a molecule's spectra as GLACIER's term pools. The check: the first form against the stage's own cosine over 194,281 candidates has a mean absolute difference of 0.0049 and a correlation of 0.9982.

**the natural products**

| the cosine | MRR@25 | against the stage's cosine | the pair model against it | Spearman with the pair model | Spearman with the stage's cosine |
|---|---:|---|---|---:|---:|
| the stage's rule on the model's rows: cut, 60 strongest, sqrt, max(0.01 Da, 15 ppm) | 0.439 | +0.004 [-0.004, +0.011] | -0.085 [-0.114, -0.057] | 0.533 | 0.994 |
| all 100 rows, no cut, sqrt, max(0.01 Da, 15 ppm) | 0.431 | -0.004 [-0.017, +0.008] | -0.078 [-0.105, -0.049] | 0.539 | 0.926 |
| all 100 rows, no cut, intensities as the model sees them, max(0.01 Da, 15 ppm) | 0.320 | -0.115 [-0.141, -0.088] | +0.033 [+0.001, +0.064] | 0.451 | 0.817 |
| all 100 rows, no cut, sqrt, 0.003 Da | 0.426 | -0.009 [-0.023, +0.004] | -0.072 [-0.101, -0.043] | 0.529 | 0.904 |
| all 100 rows, no cut, sqrt, 0.03 Da | 0.423 | -0.012 [-0.027, +0.001] | -0.070 [-0.097, -0.042] | 0.532 | 0.891 |
| all 100 rows, no cut, sqrt, 0.1 Da | 0.403 | -0.032 [-0.049, -0.016] | -0.049 [-0.076, -0.022] | 0.496 | 0.816 |
| all 100 rows, no cut, sqrt, 0.3 Da | 0.399 | -0.036 [-0.054, -0.019] | -0.046 [-0.073, -0.019] | 0.488 | 0.806 |
| all 100 rows, no cut, sqrt, 1 Da | 0.385 | -0.050 [-0.068, -0.033] | -0.031 [-0.057, -0.006] | 0.469 | 0.771 |

**GNPS timsTOF stress**

| the cosine | MRR@25 | against the stage's cosine | the pair model against it | Spearman with the pair model | Spearman with the stage's cosine |
|---|---:|---|---|---:|---:|
| the stage's rule on the model's rows: cut, 60 strongest, sqrt, max(0.01 Da, 15 ppm) | 0.555 | +0.002 [-0.001, +0.005] | -0.136 [-0.153, -0.120] | 0.432 | 0.989 |
| all 100 rows, no cut, sqrt, max(0.01 Da, 15 ppm) | 0.539 | -0.015 [-0.023, -0.008] | -0.120 [-0.137, -0.103] | 0.423 | 0.917 |
| all 100 rows, no cut, intensities as the model sees them, max(0.01 Da, 15 ppm) | 0.436 | -0.118 [-0.132, -0.105] | -0.017 [-0.036, +0.001] | 0.340 | 0.804 |
| all 100 rows, no cut, sqrt, 0.003 Da | 0.488 | -0.066 [-0.078, -0.055] | -0.069 [-0.086, -0.052] | 0.407 | 0.877 |
| all 100 rows, no cut, sqrt, 0.03 Da | 0.533 | -0.021 [-0.029, -0.013] | -0.114 [-0.132, -0.097] | 0.418 | 0.866 |
| all 100 rows, no cut, sqrt, 0.1 Da | 0.519 | -0.035 [-0.045, -0.026] | -0.100 [-0.118, -0.082] | 0.377 | 0.798 |
| all 100 rows, no cut, sqrt, 0.3 Da | 0.518 | -0.035 [-0.045, -0.026] | -0.099 [-0.118, -0.082] | 0.374 | 0.794 |
| all 100 rows, no cut, sqrt, 1 Da | 0.494 | -0.060 [-0.071, -0.049] | -0.075 [-0.093, -0.057] | 0.359 | 0.747 |

