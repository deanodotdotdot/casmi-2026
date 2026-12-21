# Downstream Paired MRR@25: `s2_neg_adduct_energy_auto` vs `baseline_0425` (Fixed `0.425` Weights, Positive Queries Held on Release `glacier_msg.ckpt`)

## Library off (`nolib`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | 0.4619 | 0.4774 | +0.0155 | [+0.0004, +0.0315] | 58 | 35 | 162 | 166 |
| CASMI 2022 transfer | the ranker never saw | 396 | 0.4106 | 0.4326 | +0.0219 | [+0.0052, +0.0395] | 56 | 30 | 115 | 121 |
| CASMI 2022 transfer | unseen: positive-only (sanity = 0.0000) | 179 | 0.4703 | 0.4703 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 59 | 59 |
| CASMI 2022 transfer | unseen: negative-only | 166 | 0.3871 | 0.4393 | +0.0523 | [+0.0125, +0.0926] | 56 | 30 | 46 | 52 |
| CASMI 2022 transfer | unseen: any negative (both + neg-only) | 166 | 0.3871 | 0.4393 | +0.0523 | [+0.0130, +0.0941] | 56 | 30 | 46 | 52 |
| CASMI 2022 transfer | never seen, no reference spectrum left | 373 | 0.3891 | 0.4136 | +0.0246 | [+0.0066, +0.0433] | 56 | 29 | 99 | 106 |
| CASMI 2022 transfer | never seen, no reference spectrum left, annotated answer | 172 | 0.4618 | 0.4915 | +0.0297 | [+0.0010, +0.0606] | 28 | 16 | 55 | 62 |
| CASMI 2022 transfer | never seen, no ref, annotated, any negative | 81 | 0.4629 | 0.5260 | +0.0631 | [+0.0013, +0.1289] | 28 | 16 | 27 | 34 |
| CASMI 2017 | every molecule | 164 | 0.5930 | 0.6508 | +0.0579 | [+0.0231, +0.0946] | 26 | 9 | 76 | 89 |
| CASMI 2017 | the ranker never saw | 49 | 0.4901 | 0.5562 | +0.0661 | [+0.0221, +0.1178] | 9 | 0 | 16 | 21 |
| CASMI 2017 | unseen: positive-only (sanity = 0.0000) | 25 | 0.4183 | 0.4183 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 6 | 6 |
| CASMI 2017 | unseen: both positive & negative | 18 | 0.5588 | 0.7051 | +0.1463 | [+0.0444, +0.2667] | 6 | 0 | 7 | 11 |
| CASMI 2017 | unseen: negative-only | 6 | 0.5833 | 0.6843 | +0.1010 | [+0.0072, +0.2645] | 3 | 0 | 3 | 4 |
| CASMI 2017 | unseen: any negative (both + neg-only) | 24 | 0.5649 | 0.6999 | +0.1350 | [+0.0512, +0.2318] | 9 | 0 | 10 | 15 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.5169 | 0.5169 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 7 | 7 |
| CASMI 2017 | never seen, no reference spectrum left, annotated answer | 16 | 0.4933 | 0.4933 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 5 | 5 |
| CASMI 2017 | never seen, no ref, annotated, any negative | 3 | 0.7778 | 0.7778 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 2 | 2 |

## Twins hidden (`twins`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | 0.4652 | 0.4831 | +0.0179 | [+0.0043, +0.0322] | 57 | 30 | 167 | 173 |
| CASMI 2022 transfer | the ranker never saw | 396 | 0.4049 | 0.4259 | +0.0209 | [+0.0050, +0.0375] | 56 | 29 | 114 | 120 |
| CASMI 2022 transfer | unseen: positive-only (sanity = 0.0000) | 179 | 0.4647 | 0.4647 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 59 | 59 |
| CASMI 2022 transfer | unseen: negative-only | 166 | 0.3810 | 0.4309 | +0.0499 | [+0.0132, +0.0880] | 56 | 29 | 45 | 51 |
| CASMI 2022 transfer | unseen: any negative (both + neg-only) | 166 | 0.3810 | 0.4309 | +0.0499 | [+0.0121, +0.0887] | 56 | 29 | 45 | 51 |
| CASMI 2022 transfer | never seen, no reference spectrum left | 373 | 0.3823 | 0.4045 | +0.0222 | [+0.0057, +0.0403] | 56 | 29 | 97 | 103 |
| CASMI 2022 transfer | never seen, no reference spectrum left, annotated answer | 172 | 0.4514 | 0.4776 | +0.0262 | [-0.0008, +0.0557] | 28 | 16 | 54 | 60 |
| CASMI 2022 transfer | never seen, no ref, annotated, any negative | 81 | 0.4597 | 0.5152 | +0.0555 | [-0.0037, +0.1174] | 28 | 16 | 27 | 33 |
| CASMI 2017 | every molecule | 164 | 0.7242 | 0.7406 | +0.0164 | [+0.0034, +0.0331] | 7 | 3 | 102 | 106 |
| CASMI 2017 | the ranker never saw | 49 | 0.5922 | 0.6296 | +0.0374 | [+0.0034, +0.0795] | 5 | 0 | 22 | 25 |
| CASMI 2017 | unseen: positive-only (sanity = 0.0000) | 25 | 0.5048 | 0.5048 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 9 | 9 |
| CASMI 2017 | unseen: both positive & negative | 18 | 0.6609 | 0.7315 | +0.0706 | [+0.0000, +0.1667] | 3 | 0 | 9 | 11 |
| CASMI 2017 | unseen: negative-only | 6 | 0.7500 | 0.8438 | +0.0938 | [+0.0000, +0.2604] | 2 | 0 | 4 | 5 |
| CASMI 2017 | unseen: any negative (both + neg-only) | 24 | 0.6832 | 0.7595 | +0.0764 | [+0.0087, +0.1580] | 5 | 0 | 13 | 16 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.4699 | 0.4699 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 6 | 6 |
| CASMI 2017 | never seen, no reference spectrum left, annotated answer | 16 | 0.4346 | 0.4346 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 4 | 4 |
| CASMI 2017 | never seen, no ref, annotated, any negative | 3 | 0.7778 | 0.7778 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 2 | 2 |

## All references hidden (`noref`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | 0.4469 | 0.4615 | +0.0146 | [+0.0002, +0.0297] | 58 | 35 | 154 | 158 |
| CASMI 2022 transfer | the ranker never saw | 396 | 0.4004 | 0.4201 | +0.0197 | [+0.0036, +0.0366] | 56 | 30 | 111 | 116 |
| CASMI 2022 transfer | unseen: positive-only (sanity = 0.0000) | 179 | 0.4550 | 0.4550 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 56 | 56 |
| CASMI 2022 transfer | unseen: negative-only | 166 | 0.3807 | 0.4276 | +0.0469 | [+0.0083, +0.0867] | 56 | 30 | 45 | 50 |
| CASMI 2022 transfer | unseen: any negative (both + neg-only) | 166 | 0.3807 | 0.4276 | +0.0469 | [+0.0094, +0.0874] | 56 | 30 | 45 | 50 |
| CASMI 2022 transfer | never seen, no reference spectrum left | 373 | 0.3823 | 0.4045 | +0.0222 | [+0.0053, +0.0400] | 56 | 29 | 97 | 103 |
| CASMI 2022 transfer | never seen, no reference spectrum left, annotated answer | 172 | 0.4514 | 0.4776 | +0.0262 | [-0.0010, +0.0561] | 28 | 16 | 54 | 60 |
| CASMI 2022 transfer | never seen, no ref, annotated, any negative | 81 | 0.4597 | 0.5152 | +0.0555 | [-0.0016, +0.1180] | 28 | 16 | 27 | 33 |
| CASMI 2017 | every molecule | 164 | 0.4908 | 0.5292 | +0.0384 | [+0.0136, +0.0651] | 22 | 9 | 55 | 62 |
| CASMI 2017 | the ranker never saw | 49 | 0.4367 | 0.4886 | +0.0519 | [+0.0154, +0.0983] | 8 | 0 | 13 | 17 |
| CASMI 2017 | unseen: positive-only (sanity = 0.0000) | 25 | 0.3772 | 0.3772 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 5 | 5 |
| CASMI 2017 | unseen: both positive & negative | 18 | 0.4706 | 0.5782 | +0.1076 | [+0.0243, +0.2130] | 5 | 0 | 5 | 8 |
| CASMI 2017 | unseen: negative-only | 6 | 0.5833 | 0.6843 | +0.1010 | [+0.0072, +0.2645] | 3 | 0 | 3 | 4 |
| CASMI 2017 | unseen: any negative (both + neg-only) | 24 | 0.4988 | 0.6048 | +0.1060 | [+0.0339, +0.1928] | 8 | 0 | 8 | 12 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.4699 | 0.4699 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 6 | 6 |
| CASMI 2017 | never seen, no reference spectrum left, annotated answer | 16 | 0.4346 | 0.4346 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 4 | 4 |
| CASMI 2017 | never seen, no ref, annotated, any negative | 3 | 0.7778 | 0.7778 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 2 | 2 |
