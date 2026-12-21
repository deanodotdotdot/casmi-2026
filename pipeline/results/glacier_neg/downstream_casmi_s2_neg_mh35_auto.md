# Downstream Paired MRR@25: `s2_neg_mh35_auto` vs `baseline_0425` (Fixed `0.425` Weights, Positive Queries Held on Release `glacier_msg.ckpt`)

## Library off (`nolib`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | 0.4619 | 0.4815 | +0.0196 | [+0.0041, +0.0355] | 58 | 34 | 162 | 168 |
| CASMI 2022 transfer | the ranker never saw | 396 | 0.4106 | 0.4375 | +0.0269 | [+0.0100, +0.0448] | 56 | 29 | 115 | 123 |
| CASMI 2022 transfer | unseen: positive-only (sanity = 0.0000) | 179 | 0.4703 | 0.4703 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 59 | 59 |
| CASMI 2022 transfer | unseen: negative-only | 166 | 0.3871 | 0.4512 | +0.0641 | [+0.0228, +0.1069] | 56 | 29 | 46 | 54 |
| CASMI 2022 transfer | unseen: any negative (both + neg-only) | 166 | 0.3871 | 0.4512 | +0.0641 | [+0.0241, +0.1066] | 56 | 29 | 46 | 54 |
| CASMI 2022 transfer | never seen, no reference spectrum left | 373 | 0.3891 | 0.4189 | +0.0299 | [+0.0115, +0.0490] | 56 | 28 | 99 | 108 |
| CASMI 2022 transfer | never seen, no reference spectrum left, annotated answer | 172 | 0.4618 | 0.5041 | +0.0423 | [+0.0126, +0.0748] | 30 | 13 | 55 | 64 |
| CASMI 2022 transfer | never seen, no ref, annotated, any negative | 81 | 0.4629 | 0.5528 | +0.0899 | [+0.0266, +0.1566] | 30 | 13 | 27 | 36 |
| CASMI 2017 | every molecule | 164 | 0.5930 | 0.6502 | +0.0572 | [+0.0225, +0.0941] | 27 | 9 | 76 | 87 |
| CASMI 2017 | the ranker never saw | 49 | 0.4901 | 0.5728 | +0.0827 | [+0.0305, +0.1439] | 11 | 0 | 16 | 22 |
| CASMI 2017 | unseen: positive-only (sanity = 0.0000) | 25 | 0.4183 | 0.4183 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 6 | 6 |
| CASMI 2017 | unseen: both positive & negative | 18 | 0.5588 | 0.7505 | +0.1917 | [+0.0714, +0.3296] | 8 | 0 | 7 | 12 |
| CASMI 2017 | unseen: negative-only | 6 | 0.5833 | 0.6837 | +0.1004 | [+0.0072, +0.2645] | 3 | 0 | 3 | 4 |
| CASMI 2017 | unseen: any negative (both + neg-only) | 24 | 0.5649 | 0.7338 | +0.1689 | [+0.0713, +0.2783] | 11 | 0 | 10 | 16 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.5169 | 0.5252 | +0.0083 | [+0.0000, +0.0250] | 1 | 0 | 7 | 7 |
| CASMI 2017 | never seen, no reference spectrum left, annotated answer | 16 | 0.4933 | 0.5038 | +0.0104 | [+0.0000, +0.0312] | 1 | 0 | 5 | 5 |
| CASMI 2017 | never seen, no ref, annotated, any negative | 3 | 0.7778 | 0.8333 | +0.0556 | [+0.0000, +0.1667] | 1 | 0 | 2 | 2 |

## Twins hidden (`twins`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | 0.4652 | 0.4870 | +0.0218 | [+0.0078, +0.0366] | 57 | 29 | 167 | 175 |
| CASMI 2022 transfer | the ranker never saw | 396 | 0.4049 | 0.4304 | +0.0255 | [+0.0093, +0.0426] | 56 | 28 | 114 | 122 |
| CASMI 2022 transfer | unseen: positive-only (sanity = 0.0000) | 179 | 0.4647 | 0.4647 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 59 | 59 |
| CASMI 2022 transfer | unseen: negative-only | 166 | 0.3810 | 0.4418 | +0.0608 | [+0.0232, +0.1001] | 56 | 28 | 45 | 53 |
| CASMI 2022 transfer | unseen: any negative (both + neg-only) | 166 | 0.3810 | 0.4418 | +0.0608 | [+0.0221, +0.1011] | 56 | 28 | 45 | 53 |
| CASMI 2022 transfer | never seen, no reference spectrum left | 373 | 0.3823 | 0.4094 | +0.0271 | [+0.0102, +0.0454] | 56 | 28 | 97 | 105 |
| CASMI 2022 transfer | never seen, no reference spectrum left, annotated answer | 172 | 0.4514 | 0.4892 | +0.0379 | [+0.0095, +0.0686] | 30 | 13 | 54 | 62 |
| CASMI 2022 transfer | never seen, no ref, annotated, any negative | 81 | 0.4597 | 0.5401 | +0.0804 | [+0.0199, +0.1441] | 30 | 13 | 27 | 35 |
| CASMI 2017 | every molecule | 164 | 0.7242 | 0.7409 | +0.0167 | [+0.0033, +0.0332] | 8 | 3 | 102 | 106 |
| CASMI 2017 | the ranker never saw | 49 | 0.5922 | 0.6324 | +0.0403 | [+0.0062, +0.0828] | 6 | 0 | 22 | 25 |
| CASMI 2017 | unseen: positive-only (sanity = 0.0000) | 25 | 0.5048 | 0.5048 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 9 | 9 |
| CASMI 2017 | unseen: both positive & negative | 18 | 0.6609 | 0.7394 | +0.0785 | [+0.0089, +0.1759] | 4 | 0 | 9 | 11 |
| CASMI 2017 | unseen: negative-only | 6 | 0.7500 | 0.8431 | +0.0931 | [+0.0000, +0.2598] | 2 | 0 | 4 | 5 |
| CASMI 2017 | unseen: any negative (both + neg-only) | 24 | 0.6832 | 0.7653 | +0.0822 | [+0.0163, +0.1631] | 6 | 0 | 13 | 16 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.4699 | 0.4782 | +0.0083 | [+0.0000, +0.0250] | 1 | 0 | 6 | 6 |
| CASMI 2017 | never seen, no reference spectrum left, annotated answer | 16 | 0.4346 | 0.4450 | +0.0104 | [+0.0000, +0.0312] | 1 | 0 | 4 | 4 |
| CASMI 2017 | never seen, no ref, annotated, any negative | 3 | 0.7778 | 0.8333 | +0.0556 | [+0.0000, +0.1667] | 1 | 0 | 2 | 2 |

## All references hidden (`noref`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | 0.4469 | 0.4652 | +0.0183 | [+0.0035, +0.0342] | 58 | 34 | 154 | 160 |
| CASMI 2022 transfer | the ranker never saw | 396 | 0.4004 | 0.4246 | +0.0242 | [+0.0078, +0.0418] | 56 | 29 | 111 | 118 |
| CASMI 2022 transfer | unseen: positive-only (sanity = 0.0000) | 179 | 0.4550 | 0.4550 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 56 | 56 |
| CASMI 2022 transfer | unseen: negative-only | 166 | 0.3807 | 0.4385 | +0.0578 | [+0.0187, +0.0987] | 56 | 29 | 45 | 52 |
| CASMI 2022 transfer | unseen: any negative (both + neg-only) | 166 | 0.3807 | 0.4385 | +0.0578 | [+0.0190, +0.0993] | 56 | 29 | 45 | 52 |
| CASMI 2022 transfer | never seen, no reference spectrum left | 373 | 0.3823 | 0.4094 | +0.0271 | [+0.0100, +0.0454] | 56 | 28 | 97 | 105 |
| CASMI 2022 transfer | never seen, no reference spectrum left, annotated answer | 172 | 0.4514 | 0.4892 | +0.0379 | [+0.0093, +0.0691] | 30 | 13 | 54 | 62 |
| CASMI 2022 transfer | never seen, no ref, annotated, any negative | 81 | 0.4597 | 0.5401 | +0.0804 | [+0.0207, +0.1432] | 30 | 13 | 27 | 35 |
| CASMI 2017 | every molecule | 164 | 0.4908 | 0.5305 | +0.0397 | [+0.0155, +0.0663] | 22 | 7 | 55 | 61 |
| CASMI 2017 | the ranker never saw | 49 | 0.4367 | 0.4953 | +0.0585 | [+0.0197, +0.1057] | 10 | 0 | 13 | 17 |
| CASMI 2017 | unseen: positive-only (sanity = 0.0000) | 25 | 0.3772 | 0.3772 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 5 | 5 |
| CASMI 2017 | unseen: both positive & negative | 18 | 0.4706 | 0.5964 | +0.1258 | [+0.0374, +0.2315] | 7 | 0 | 5 | 8 |
| CASMI 2017 | unseen: negative-only | 6 | 0.5833 | 0.6837 | +0.1004 | [+0.0072, +0.2645] | 3 | 0 | 3 | 4 |
| CASMI 2017 | unseen: any negative (both + neg-only) | 24 | 0.4988 | 0.6183 | +0.1195 | [+0.0458, +0.2078] | 10 | 0 | 8 | 12 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.4699 | 0.4782 | +0.0083 | [+0.0000, +0.0250] | 1 | 0 | 6 | 6 |
| CASMI 2017 | never seen, no reference spectrum left, annotated answer | 16 | 0.4346 | 0.4450 | +0.0104 | [+0.0000, +0.0312] | 1 | 0 | 4 | 4 |
| CASMI 2017 | never seen, no ref, annotated, any negative | 3 | 0.7778 | 0.8333 | +0.0556 | [+0.0000, +0.1667] | 1 | 0 | 2 | 2 |
