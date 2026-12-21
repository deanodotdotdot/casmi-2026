# Downstream Paired MRR@25: `s2_neg_mh35_timstof` vs `baseline_0425` (Fixed `0.425` Weights, Positive Queries Held on Release `glacier_msg.ckpt`)

## Library off (`nolib`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | 0.4619 | 0.4787 | +0.0167 | [+0.0022, +0.0318] | 57 | 36 | 162 | 169 |
| CASMI 2022 transfer | the ranker never saw | 396 | 0.4106 | 0.4326 | +0.0220 | [+0.0058, +0.0382] | 53 | 32 | 115 | 123 |
| CASMI 2022 transfer | unseen: positive-only (sanity = 0.0000) | 179 | 0.4703 | 0.4703 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 59 | 59 |
| CASMI 2022 transfer | unseen: negative-only | 166 | 0.3871 | 0.4396 | +0.0525 | [+0.0150, +0.0911] | 53 | 32 | 46 | 54 |
| CASMI 2022 transfer | unseen: any negative (both + neg-only) | 166 | 0.3871 | 0.4396 | +0.0525 | [+0.0145, +0.0914] | 53 | 32 | 46 | 54 |
| CASMI 2022 transfer | never seen, no reference spectrum left | 373 | 0.3891 | 0.4137 | +0.0247 | [+0.0082, +0.0419] | 53 | 31 | 99 | 108 |
| CASMI 2022 transfer | never seen, no reference spectrum left, annotated answer | 172 | 0.4618 | 0.4919 | +0.0301 | [+0.0004, +0.0613] | 26 | 17 | 55 | 62 |
| CASMI 2022 transfer | never seen, no ref, annotated, any negative | 81 | 0.4629 | 0.5267 | +0.0639 | [+0.0010, +0.1272] | 26 | 17 | 27 | 34 |
| CASMI 2017 | every molecule | 164 | 0.5930 | 0.6497 | +0.0567 | [+0.0220, +0.0937] | 25 | 10 | 76 | 87 |
| CASMI 2017 | the ranker never saw | 49 | 0.4901 | 0.5702 | +0.0801 | [+0.0275, +0.1412] | 9 | 1 | 16 | 22 |
| CASMI 2017 | unseen: positive-only (sanity = 0.0000) | 25 | 0.4183 | 0.4183 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 6 | 6 |
| CASMI 2017 | unseen: both positive & negative | 18 | 0.5588 | 0.7431 | +0.1843 | [+0.0611, +0.3241] | 6 | 1 | 7 | 12 |
| CASMI 2017 | unseen: negative-only | 6 | 0.5833 | 0.6847 | +0.1014 | [+0.0069, +0.2639] | 3 | 0 | 3 | 4 |
| CASMI 2017 | unseen: any negative (both + neg-only) | 24 | 0.5649 | 0.7285 | +0.1635 | [+0.0653, +0.2743] | 9 | 1 | 10 | 16 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.5169 | 0.5169 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 7 | 7 |
| CASMI 2017 | never seen, no reference spectrum left, annotated answer | 16 | 0.4933 | 0.4933 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 5 | 5 |
| CASMI 2017 | never seen, no ref, annotated, any negative | 3 | 0.7778 | 0.7778 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 2 | 2 |

## Twins hidden (`twins`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | 0.4652 | 0.4850 | +0.0198 | [+0.0066, +0.0337] | 55 | 32 | 167 | 177 |
| CASMI 2022 transfer | the ranker never saw | 396 | 0.4049 | 0.4272 | +0.0222 | [+0.0072, +0.0380] | 53 | 31 | 114 | 123 |
| CASMI 2022 transfer | unseen: positive-only (sanity = 0.0000) | 179 | 0.4647 | 0.4647 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 59 | 59 |
| CASMI 2022 transfer | unseen: negative-only | 166 | 0.3810 | 0.4340 | +0.0530 | [+0.0174, +0.0907] | 53 | 31 | 45 | 54 |
| CASMI 2022 transfer | unseen: any negative (both + neg-only) | 166 | 0.3810 | 0.4340 | +0.0530 | [+0.0167, +0.0916] | 53 | 31 | 45 | 54 |
| CASMI 2022 transfer | never seen, no reference spectrum left | 373 | 0.3823 | 0.4059 | +0.0236 | [+0.0073, +0.0408] | 53 | 31 | 97 | 106 |
| CASMI 2022 transfer | never seen, no reference spectrum left, annotated answer | 172 | 0.4514 | 0.4802 | +0.0288 | [+0.0001, +0.0595] | 26 | 17 | 54 | 61 |
| CASMI 2022 transfer | never seen, no ref, annotated, any negative | 81 | 0.4597 | 0.5208 | +0.0611 | [-0.0020, +0.1238] | 26 | 17 | 27 | 34 |
| CASMI 2017 | every molecule | 164 | 0.7242 | 0.7406 | +0.0164 | [+0.0032, +0.0330] | 7 | 3 | 102 | 106 |
| CASMI 2017 | the ranker never saw | 49 | 0.5922 | 0.6303 | +0.0382 | [+0.0042, +0.0804] | 5 | 0 | 22 | 25 |
| CASMI 2017 | unseen: positive-only (sanity = 0.0000) | 25 | 0.5048 | 0.5048 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 9 | 9 |
| CASMI 2017 | unseen: both positive & negative | 18 | 0.6609 | 0.7333 | +0.0725 | [+0.0000, +0.1667] | 3 | 0 | 9 | 11 |
| CASMI 2017 | unseen: negative-only | 6 | 0.7500 | 0.8444 | +0.0944 | [+0.0000, +0.2611] | 2 | 0 | 4 | 5 |
| CASMI 2017 | unseen: any negative (both + neg-only) | 24 | 0.6832 | 0.7611 | +0.0780 | [+0.0113, +0.1601] | 5 | 0 | 13 | 16 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.4699 | 0.4699 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 6 | 6 |
| CASMI 2017 | never seen, no reference spectrum left, annotated answer | 16 | 0.4346 | 0.4346 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 4 | 4 |
| CASMI 2017 | never seen, no ref, annotated, any negative | 3 | 0.7778 | 0.7778 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 2 | 2 |

## All references hidden (`noref`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | 0.4469 | 0.4637 | +0.0167 | [+0.0027, +0.0313] | 57 | 36 | 154 | 162 |
| CASMI 2022 transfer | the ranker never saw | 396 | 0.4004 | 0.4214 | +0.0210 | [+0.0053, +0.0372] | 53 | 32 | 111 | 119 |
| CASMI 2022 transfer | unseen: positive-only (sanity = 0.0000) | 179 | 0.4550 | 0.4550 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 56 | 56 |
| CASMI 2022 transfer | unseen: negative-only | 166 | 0.3807 | 0.4307 | +0.0500 | [+0.0128, +0.0888] | 53 | 32 | 45 | 53 |
| CASMI 2022 transfer | unseen: any negative (both + neg-only) | 166 | 0.3807 | 0.4307 | +0.0500 | [+0.0132, +0.0874] | 53 | 32 | 45 | 53 |
| CASMI 2022 transfer | never seen, no reference spectrum left | 373 | 0.3823 | 0.4059 | +0.0236 | [+0.0074, +0.0410] | 53 | 31 | 97 | 106 |
| CASMI 2022 transfer | never seen, no reference spectrum left, annotated answer | 172 | 0.4514 | 0.4802 | +0.0288 | [-0.0002, +0.0589] | 26 | 17 | 54 | 61 |
| CASMI 2022 transfer | never seen, no ref, annotated, any negative | 81 | 0.4597 | 0.5208 | +0.0611 | [-0.0016, +0.1247] | 26 | 17 | 27 | 34 |
| CASMI 2017 | every molecule | 164 | 0.4908 | 0.5299 | +0.0390 | [+0.0148, +0.0657] | 20 | 8 | 55 | 61 |
| CASMI 2017 | the ranker never saw | 49 | 0.4367 | 0.4921 | +0.0554 | [+0.0167, +0.1028] | 8 | 1 | 13 | 17 |
| CASMI 2017 | unseen: positive-only (sanity = 0.0000) | 25 | 0.3772 | 0.3772 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 5 | 5 |
| CASMI 2017 | unseen: both positive & negative | 18 | 0.4706 | 0.5875 | +0.1169 | [+0.0264, +0.2243] | 5 | 1 | 5 | 8 |
| CASMI 2017 | unseen: negative-only | 6 | 0.5833 | 0.6847 | +0.1014 | [+0.0069, +0.2639] | 3 | 0 | 3 | 4 |
| CASMI 2017 | unseen: any negative (both + neg-only) | 24 | 0.4988 | 0.6118 | +0.1130 | [+0.0377, +0.2019] | 8 | 1 | 8 | 12 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.4699 | 0.4699 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 6 | 6 |
| CASMI 2017 | never seen, no reference spectrum left, annotated answer | 16 | 0.4346 | 0.4346 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 4 | 4 |
| CASMI 2017 | never seen, no ref, annotated, any negative | 3 | 0.7778 | 0.7778 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 2 | 2 |
