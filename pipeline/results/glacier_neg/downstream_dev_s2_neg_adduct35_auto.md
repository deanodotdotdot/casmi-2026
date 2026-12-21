# Downstream Paired MRR@25: `s2_neg_adduct35_auto` vs `baseline_0425` (Fixed `0.425` Weights, Positive Queries Held on Release `glacier_msg.ckpt`)

## Library off (`nolib`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.8420 | 0.8297 | -0.0123 | [-0.0340, +0.0079] | 7 | 11 | 131 | 128 |
| Enveda natural products | the ranker never saw | 171 | 0.8420 | 0.8297 | -0.0123 | [-0.0340, +0.0076] | 7 | 11 | 131 | 128 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.8646 | 0.8646 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 57 | 57 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.8304 | 0.8108 | -0.0195 | [-0.0605, +0.0168] | 6 | 8 | 61 | 58 |
| Enveda natural products | unseen: negative-only | 18 | 0.8056 | 0.7778 | -0.0278 | [-0.1111, +0.0556] | 1 | 3 | 13 | 13 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.8259 | 0.8049 | -0.0210 | [-0.0566, +0.0126] | 7 | 11 | 74 | 71 |
| Public natural products | every molecule | 3,332 | 0.7306 | 0.7421 | +0.0116 | [+0.0071, +0.0161] | 223 | 123 | 2079 | 2122 |
| Public natural products | the ranker never saw | 867 | 0.6436 | 0.6633 | +0.0198 | [+0.0081, +0.0318] | 123 | 68 | 461 | 478 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.6776 | 0.6776 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 126 | 126 |
| Public natural products | unseen: both positive & negative | 442 | 0.6685 | 0.6885 | +0.0200 | [+0.0054, +0.0348] | 70 | 39 | 243 | 252 |
| Public natural products | unseen: negative-only | 195 | 0.5712 | 0.6138 | +0.0426 | [+0.0019, +0.0832] | 53 | 29 | 88 | 96 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.6387 | 0.6656 | +0.0269 | [+0.0104, +0.0430] | 123 | 68 | 331 | 348 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5580 | 0.6455 | +0.0875 | [+0.0327, +0.1503] | 9 | 1 | 14 | 17 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5580 | 0.6455 | +0.0875 | [+0.0333, +0.1502] | 9 | 1 | 14 | 17 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5948 | 0.6935 | +0.0987 | [+0.0394, +0.1688] | 9 | 1 | 14 | 17 |

## Twins hidden (`twins`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.8646 | 0.8580 | -0.0067 | [-0.0228, +0.0066] | 3 | 5 | 136 | 135 |
| Enveda natural products | the ranker never saw | 171 | 0.8646 | 0.8580 | -0.0067 | [-0.0228, +0.0068] | 3 | 5 | 136 | 135 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.8991 | 0.8991 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 60 | 60 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.8579 | 0.8420 | -0.0159 | [-0.0464, +0.0063] | 2 | 4 | 64 | 62 |
| Enveda natural products | unseen: negative-only | 18 | 0.7593 | 0.7685 | +0.0093 | [-0.0556, +0.0833] | 1 | 1 | 12 | 13 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.8402 | 0.8288 | -0.0114 | [-0.0380, +0.0116] | 3 | 5 | 76 | 75 |
| Public natural products | every molecule | 3,332 | 0.7396 | 0.7466 | +0.0070 | [+0.0040, +0.0101] | 143 | 80 | 2090 | 2111 |
| Public natural products | the ranker never saw | 867 | 0.6936 | 0.7026 | +0.0089 | [+0.0014, +0.0167] | 71 | 38 | 509 | 511 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.7429 | 0.7429 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 145 | 145 |
| Public natural products | unseen: both positive & negative | 442 | 0.7122 | 0.7201 | +0.0078 | [-0.0004, +0.0165] | 40 | 21 | 263 | 263 |
| Public natural products | unseen: negative-only | 195 | 0.6226 | 0.6447 | +0.0220 | [-0.0073, +0.0511] | 31 | 17 | 97 | 99 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.6848 | 0.6970 | +0.0122 | [+0.0014, +0.0229] | 71 | 38 | 360 | 362 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5375 | 0.6107 | +0.0732 | [+0.0238, +0.1335] | 8 | 1 | 13 | 15 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5375 | 0.6107 | +0.0732 | [+0.0240, +0.1321] | 8 | 1 | 13 | 15 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5733 | 0.6559 | +0.0826 | [+0.0280, +0.1486] | 8 | 1 | 13 | 15 |

## All references hidden (`noref`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.7181 | 0.7089 | -0.0092 | [-0.0268, +0.0055] | 5 | 9 | 96 | 94 |
| Enveda natural products | the ranker never saw | 171 | 0.7181 | 0.7089 | -0.0092 | [-0.0267, +0.0055] | 5 | 9 | 96 | 94 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.7683 | 0.7683 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 45 | 45 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.6783 | 0.6593 | -0.0191 | [-0.0522, +0.0071] | 4 | 6 | 41 | 38 |
| Enveda natural products | unseen: negative-only | 18 | 0.7014 | 0.7006 | -0.0008 | [-0.0648, +0.0733] | 1 | 3 | 10 | 11 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.6825 | 0.6667 | -0.0158 | [-0.0456, +0.0098] | 5 | 9 | 51 | 49 |
| Public natural products | every molecule | 3,332 | 0.6535 | 0.6626 | +0.0090 | [+0.0056, +0.0126] | 207 | 114 | 1696 | 1725 |
| Public natural products | the ranker never saw | 867 | 0.5646 | 0.5793 | +0.0146 | [+0.0047, +0.0245] | 115 | 64 | 358 | 366 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.6125 | 0.6125 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 103 | 103 |
| Public natural products | unseen: both positive & negative | 442 | 0.5790 | 0.5911 | +0.0121 | [+0.0012, +0.0231] | 67 | 37 | 187 | 189 |
| Public natural products | unseen: negative-only | 195 | 0.4949 | 0.5325 | +0.0376 | [+0.0024, +0.0732] | 48 | 27 | 64 | 70 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.5533 | 0.5732 | +0.0199 | [+0.0066, +0.0331] | 115 | 64 | 251 | 259 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5375 | 0.6107 | +0.0732 | [+0.0240, +0.1319] | 8 | 1 | 13 | 15 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5375 | 0.6107 | +0.0732 | [+0.0238, +0.1337] | 8 | 1 | 13 | 15 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5733 | 0.6559 | +0.0826 | [+0.0278, +0.1498] | 8 | 1 | 13 | 15 |
