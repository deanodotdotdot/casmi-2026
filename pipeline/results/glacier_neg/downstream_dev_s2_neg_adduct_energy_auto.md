# Downstream Paired MRR@25: `s2_neg_adduct_energy_auto` vs `baseline_0425` (Fixed `0.425` Weights, Positive Queries Held on Release `glacier_msg.ckpt`)

## Library off (`nolib`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.8420 | 0.8471 | +0.0051 | [-0.0151, +0.0254] | 8 | 8 | 131 | 133 |
| Enveda natural products | the ranker never saw | 171 | 0.8420 | 0.8471 | +0.0051 | [-0.0151, +0.0255] | 8 | 8 | 131 | 133 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.8646 | 0.8646 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 57 | 57 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.8304 | 0.8288 | -0.0016 | [-0.0366, +0.0328] | 5 | 7 | 61 | 61 |
| Enveda natural products | unseen: negative-only | 18 | 0.8056 | 0.8611 | +0.0556 | [-0.0556, +0.1667] | 3 | 1 | 13 | 15 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.8259 | 0.8346 | +0.0087 | [-0.0255, +0.0442] | 8 | 8 | 74 | 76 |
| Public natural products | every molecule | 3,332 | 0.7306 | 0.7466 | +0.0161 | [+0.0115, +0.0207] | 245 | 109 | 2079 | 2139 |
| Public natural products | the ranker never saw | 867 | 0.6436 | 0.6728 | +0.0292 | [+0.0178, +0.0409] | 134 | 56 | 461 | 483 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.6776 | 0.6776 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 126 | 126 |
| Public natural products | unseen: both positive & negative | 442 | 0.6685 | 0.6977 | +0.0291 | [+0.0139, +0.0448] | 78 | 34 | 243 | 255 |
| Public natural products | unseen: negative-only | 195 | 0.5712 | 0.6351 | +0.0639 | [+0.0270, +0.1007] | 56 | 22 | 88 | 98 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.6387 | 0.6785 | +0.0398 | [+0.0239, +0.0556] | 134 | 56 | 331 | 353 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5580 | 0.6582 | +0.1002 | [+0.0429, +0.1652] | 10 | 1 | 14 | 18 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5580 | 0.6582 | +0.1002 | [+0.0421, +0.1654] | 10 | 1 | 14 | 18 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5948 | 0.7079 | +0.1131 | [+0.0495, +0.1850] | 10 | 1 | 14 | 18 |

## Twins hidden (`twins`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.8646 | 0.8674 | +0.0028 | [-0.0132, +0.0185] | 4 | 4 | 136 | 137 |
| Enveda natural products | the ranker never saw | 171 | 0.8646 | 0.8674 | +0.0028 | [-0.0132, +0.0184] | 4 | 4 | 136 | 137 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.8991 | 0.8991 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 60 | 60 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.8579 | 0.8516 | -0.0063 | [-0.0356, +0.0201] | 2 | 4 | 64 | 63 |
| Enveda natural products | unseen: negative-only | 18 | 0.7593 | 0.8148 | +0.0556 | [+0.0000, +0.1389] | 2 | 0 | 12 | 14 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.8402 | 0.8450 | +0.0048 | [-0.0218, +0.0317] | 4 | 4 | 76 | 77 |
| Public natural products | every molecule | 3,332 | 0.7396 | 0.7486 | +0.0090 | [+0.0059, +0.0124] | 156 | 77 | 2090 | 2120 |
| Public natural products | the ranker never saw | 867 | 0.6936 | 0.7053 | +0.0116 | [+0.0036, +0.0201] | 76 | 36 | 509 | 513 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.7429 | 0.7429 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 145 | 145 |
| Public natural products | unseen: both positive & negative | 442 | 0.7122 | 0.7231 | +0.0109 | [+0.0008, +0.0213] | 43 | 22 | 263 | 266 |
| Public natural products | unseen: negative-only | 195 | 0.6226 | 0.6498 | +0.0272 | [-0.0017, +0.0565] | 33 | 14 | 97 | 98 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.6848 | 0.7007 | +0.0158 | [+0.0043, +0.0270] | 76 | 36 | 360 | 364 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5375 | 0.6234 | +0.0859 | [+0.0319, +0.1506] | 9 | 1 | 13 | 16 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5375 | 0.6234 | +0.0859 | [+0.0319, +0.1484] | 9 | 1 | 13 | 16 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5733 | 0.6703 | +0.0970 | [+0.0376, +0.1651] | 9 | 1 | 13 | 16 |

## All references hidden (`noref`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.7181 | 0.7223 | +0.0042 | [-0.0138, +0.0221] | 8 | 7 | 96 | 97 |
| Enveda natural products | the ranker never saw | 171 | 0.7181 | 0.7223 | +0.0042 | [-0.0138, +0.0222] | 8 | 7 | 96 | 97 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.7683 | 0.7683 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 45 | 45 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.6783 | 0.6749 | -0.0034 | [-0.0327, +0.0239] | 5 | 6 | 41 | 40 |
| Enveda natural products | unseen: negative-only | 18 | 0.7014 | 0.7569 | +0.0556 | [-0.0556, +0.1667] | 3 | 1 | 10 | 12 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.6825 | 0.6897 | +0.0072 | [-0.0235, +0.0369] | 8 | 7 | 51 | 52 |
| Public natural products | every molecule | 3,332 | 0.6535 | 0.6654 | +0.0119 | [+0.0083, +0.0154] | 226 | 101 | 1696 | 1734 |
| Public natural products | the ranker never saw | 867 | 0.5646 | 0.5858 | +0.0212 | [+0.0115, +0.0311] | 127 | 51 | 358 | 369 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.6125 | 0.6125 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 103 | 103 |
| Public natural products | unseen: both positive & negative | 442 | 0.5790 | 0.5955 | +0.0164 | [+0.0044, +0.0286] | 75 | 31 | 187 | 190 |
| Public natural products | unseen: negative-only | 195 | 0.4949 | 0.5517 | +0.0568 | [+0.0243, +0.0899] | 52 | 20 | 64 | 72 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.5533 | 0.5821 | +0.0288 | [+0.0159, +0.0419] | 127 | 51 | 251 | 262 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5375 | 0.6234 | +0.0859 | [+0.0319, +0.1479] | 9 | 1 | 13 | 16 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5375 | 0.6234 | +0.0859 | [+0.0317, +0.1492] | 9 | 1 | 13 | 16 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5733 | 0.6703 | +0.0970 | [+0.0387, +0.1681] | 9 | 1 | 13 | 16 |
