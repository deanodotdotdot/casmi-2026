# Downstream Paired MRR@25: `s2_neg_mh35_auto` vs `baseline_0425` (Fixed `0.425` Weights, Positive Queries Held on Release `glacier_msg.ckpt`)

## Library off (`nolib`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.8420 | 0.8385 | -0.0034 | [-0.0242, +0.0167] | 7 | 9 | 131 | 130 |
| Enveda natural products | the ranker never saw | 171 | 0.8420 | 0.8385 | -0.0034 | [-0.0243, +0.0165] | 7 | 9 | 131 | 130 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.8646 | 0.8646 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 57 | 57 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.8304 | 0.8252 | -0.0051 | [-0.0446, +0.0319] | 6 | 7 | 61 | 60 |
| Enveda natural products | unseen: negative-only | 18 | 0.8056 | 0.7963 | -0.0093 | [-0.0926, +0.0741] | 1 | 2 | 13 | 13 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.8259 | 0.8200 | -0.0059 | [-0.0402, +0.0277] | 7 | 9 | 74 | 73 |
| Public natural products | every molecule | 3,332 | 0.7306 | 0.7422 | +0.0116 | [+0.0071, +0.0162] | 224 | 123 | 2079 | 2122 |
| Public natural products | the ranker never saw | 867 | 0.6436 | 0.6635 | +0.0199 | [+0.0084, +0.0321] | 124 | 68 | 461 | 478 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.6776 | 0.6776 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 126 | 126 |
| Public natural products | unseen: both positive & negative | 442 | 0.6685 | 0.6881 | +0.0196 | [+0.0054, +0.0342] | 71 | 38 | 243 | 251 |
| Public natural products | unseen: negative-only | 195 | 0.5712 | 0.6155 | +0.0443 | [+0.0033, +0.0852] | 53 | 30 | 88 | 97 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.6387 | 0.6659 | +0.0271 | [+0.0105, +0.0433] | 124 | 68 | 331 | 348 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5580 | 0.6597 | +0.1017 | [+0.0405, +0.1733] | 9 | 1 | 14 | 18 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5580 | 0.6597 | +0.1017 | [+0.0405, +0.1724] | 9 | 1 | 14 | 18 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5948 | 0.7097 | +0.1149 | [+0.0466, +0.1928] | 9 | 1 | 14 | 18 |

## Twins hidden (`twins`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.8646 | 0.8639 | -0.0007 | [-0.0168, +0.0141] | 3 | 4 | 136 | 136 |
| Enveda natural products | the ranker never saw | 171 | 0.8646 | 0.8639 | -0.0007 | [-0.0168, +0.0140] | 3 | 4 | 136 | 136 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.8991 | 0.8991 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 60 | 60 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.8579 | 0.8564 | -0.0016 | [-0.0314, +0.0234] | 2 | 3 | 64 | 64 |
| Enveda natural products | unseen: negative-only | 18 | 0.7593 | 0.7593 | +0.0000 | [-0.0833, +0.0833] | 1 | 1 | 12 | 12 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.8402 | 0.8389 | -0.0013 | [-0.0282, +0.0246] | 3 | 4 | 76 | 76 |
| Public natural products | every molecule | 3,332 | 0.7396 | 0.7467 | +0.0071 | [+0.0041, +0.0103] | 144 | 81 | 2090 | 2112 |
| Public natural products | the ranker never saw | 867 | 0.6936 | 0.7031 | +0.0095 | [+0.0018, +0.0175] | 72 | 39 | 509 | 512 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.7429 | 0.7429 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 145 | 145 |
| Public natural products | unseen: both positive & negative | 442 | 0.7122 | 0.7203 | +0.0081 | [-0.0002, +0.0167] | 41 | 21 | 263 | 263 |
| Public natural products | unseen: negative-only | 195 | 0.6226 | 0.6463 | +0.0237 | [-0.0067, +0.0537] | 31 | 18 | 97 | 100 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.6848 | 0.6977 | +0.0129 | [+0.0018, +0.0239] | 72 | 39 | 360 | 363 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5375 | 0.6250 | +0.0875 | [+0.0310, +0.1573] | 8 | 1 | 13 | 16 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5375 | 0.6250 | +0.0875 | [+0.0295, +0.1554] | 8 | 1 | 13 | 16 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5733 | 0.6720 | +0.0987 | [+0.0349, +0.1738] | 8 | 1 | 13 | 16 |

## All references hidden (`noref`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.7181 | 0.7149 | -0.0032 | [-0.0207, +0.0134] | 5 | 7 | 96 | 95 |
| Enveda natural products | the ranker never saw | 171 | 0.7181 | 0.7149 | -0.0032 | [-0.0201, +0.0130] | 5 | 7 | 96 | 95 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.7683 | 0.7683 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 45 | 45 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.6783 | 0.6736 | -0.0047 | [-0.0368, +0.0240] | 4 | 5 | 41 | 40 |
| Enveda natural products | unseen: negative-only | 18 | 0.7014 | 0.6921 | -0.0093 | [-0.0926, +0.0741] | 1 | 2 | 10 | 10 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.6825 | 0.6770 | -0.0055 | [-0.0350, +0.0220] | 5 | 7 | 51 | 50 |
| Public natural products | every molecule | 3,332 | 0.6535 | 0.6627 | +0.0092 | [+0.0057, +0.0128] | 207 | 114 | 1696 | 1726 |
| Public natural products | the ranker never saw | 867 | 0.5646 | 0.5798 | +0.0152 | [+0.0053, +0.0252] | 115 | 64 | 358 | 367 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.6125 | 0.6125 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 103 | 103 |
| Public natural products | unseen: both positive & negative | 442 | 0.5790 | 0.5915 | +0.0124 | [+0.0014, +0.0236] | 67 | 36 | 187 | 189 |
| Public natural products | unseen: negative-only | 195 | 0.4949 | 0.5342 | +0.0393 | [+0.0029, +0.0754] | 48 | 28 | 64 | 71 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.5533 | 0.5739 | +0.0207 | [+0.0071, +0.0341] | 115 | 64 | 251 | 260 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5375 | 0.6250 | +0.0875 | [+0.0302, +0.1562] | 8 | 1 | 13 | 16 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5375 | 0.6250 | +0.0875 | [+0.0286, +0.1583] | 8 | 1 | 13 | 16 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5733 | 0.6720 | +0.0987 | [+0.0342, +0.1760] | 8 | 1 | 13 | 16 |
