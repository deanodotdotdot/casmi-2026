# Downstream Paired MRR@25: `s2_neg_mh35_timstof` vs `baseline_0425` (Fixed `0.425` Weights, Positive Queries Held on Release `glacier_msg.ckpt`)

## Library off (`nolib`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.8420 | 0.8385 | -0.0034 | [-0.0242, +0.0167] | 7 | 9 | 131 | 130 |
| Enveda natural products | the ranker never saw | 171 | 0.8420 | 0.8385 | -0.0034 | [-0.0243, +0.0165] | 7 | 9 | 131 | 130 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.8646 | 0.8646 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 57 | 57 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.8304 | 0.8252 | -0.0051 | [-0.0446, +0.0319] | 6 | 7 | 61 | 60 |
| Enveda natural products | unseen: negative-only | 18 | 0.8056 | 0.7963 | -0.0093 | [-0.0926, +0.0741] | 1 | 2 | 13 | 13 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.8259 | 0.8200 | -0.0059 | [-0.0402, +0.0277] | 7 | 9 | 74 | 73 |
| Public natural products | every molecule | 3,332 | 0.7306 | 0.7440 | +0.0134 | [+0.0086, +0.0183] | 244 | 142 | 2079 | 2135 |
| Public natural products | the ranker never saw | 867 | 0.6436 | 0.6676 | +0.0240 | [+0.0115, +0.0366] | 126 | 73 | 461 | 484 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.6776 | 0.6776 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 126 | 126 |
| Public natural products | unseen: both positive & negative | 442 | 0.6685 | 0.6877 | +0.0191 | [+0.0025, +0.0359] | 71 | 46 | 243 | 251 |
| Public natural products | unseen: negative-only | 195 | 0.5712 | 0.6347 | +0.0636 | [+0.0251, +0.1030] | 55 | 27 | 88 | 103 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.6387 | 0.6715 | +0.0327 | [+0.0157, +0.0494] | 126 | 73 | 331 | 354 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5580 | 0.6324 | +0.0744 | [+0.0254, +0.1335] | 10 | 1 | 14 | 17 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5580 | 0.6324 | +0.0744 | [+0.0261, +0.1327] | 10 | 1 | 14 | 17 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5948 | 0.6788 | +0.0840 | [+0.0296, +0.1492] | 10 | 1 | 14 | 17 |

## Twins hidden (`twins`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.8646 | 0.8639 | -0.0007 | [-0.0168, +0.0141] | 3 | 4 | 136 | 136 |
| Enveda natural products | the ranker never saw | 171 | 0.8646 | 0.8639 | -0.0007 | [-0.0168, +0.0140] | 3 | 4 | 136 | 136 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.8991 | 0.8991 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 60 | 60 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.8579 | 0.8564 | -0.0016 | [-0.0314, +0.0234] | 2 | 3 | 64 | 64 |
| Enveda natural products | unseen: negative-only | 18 | 0.7593 | 0.7593 | +0.0000 | [-0.0833, +0.0833] | 1 | 1 | 12 | 12 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.8402 | 0.8389 | -0.0013 | [-0.0282, +0.0246] | 3 | 4 | 76 | 76 |
| Public natural products | every molecule | 3,332 | 0.7396 | 0.7472 | +0.0076 | [+0.0045, +0.0110] | 154 | 88 | 2090 | 2115 |
| Public natural products | the ranker never saw | 867 | 0.6936 | 0.7058 | +0.0122 | [+0.0042, +0.0203] | 73 | 41 | 509 | 515 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.7429 | 0.7429 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 145 | 145 |
| Public natural products | unseen: both positive & negative | 442 | 0.7122 | 0.7204 | +0.0081 | [-0.0017, +0.0181] | 39 | 27 | 263 | 263 |
| Public natural products | unseen: negative-only | 195 | 0.6226 | 0.6583 | +0.0357 | [+0.0072, +0.0647] | 34 | 14 | 97 | 103 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.6848 | 0.7014 | +0.0166 | [+0.0055, +0.0275] | 73 | 41 | 360 | 366 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5375 | 0.6119 | +0.0744 | [+0.0252, +0.1349] | 10 | 1 | 13 | 16 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5375 | 0.6119 | +0.0744 | [+0.0248, +0.1329] | 10 | 1 | 13 | 16 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5733 | 0.6573 | +0.0840 | [+0.0293, +0.1488] | 10 | 1 | 13 | 16 |

## All references hidden (`noref`)

| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | every molecule | 171 | 0.7181 | 0.7149 | -0.0032 | [-0.0207, +0.0134] | 5 | 7 | 96 | 95 |
| Enveda natural products | the ranker never saw | 171 | 0.7181 | 0.7149 | -0.0032 | [-0.0201, +0.0130] | 5 | 7 | 96 | 95 |
| Enveda natural products | unseen: positive-only (sanity = 0.0000) | 71 | 0.7683 | 0.7683 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 45 | 45 |
| Enveda natural products | unseen: both positive & negative | 82 | 0.6783 | 0.6736 | -0.0047 | [-0.0368, +0.0240] | 4 | 5 | 41 | 40 |
| Enveda natural products | unseen: negative-only | 18 | 0.7014 | 0.6921 | -0.0093 | [-0.0926, +0.0741] | 1 | 2 | 10 | 10 |
| Enveda natural products | unseen: any negative (both + neg-only) | 100 | 0.6825 | 0.6770 | -0.0055 | [-0.0350, +0.0220] | 5 | 7 | 51 | 50 |
| Public natural products | every molecule | 3,332 | 0.6535 | 0.6634 | +0.0099 | [+0.0060, +0.0137] | 224 | 132 | 1696 | 1731 |
| Public natural products | the ranker never saw | 867 | 0.5646 | 0.5812 | +0.0165 | [+0.0063, +0.0270] | 117 | 70 | 358 | 369 |
| Public natural products | unseen: positive-only (sanity = 0.0000) | 215 | 0.6125 | 0.6125 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 103 | 103 |
| Public natural products | unseen: both positive & negative | 442 | 0.5790 | 0.5880 | +0.0090 | [-0.0038, +0.0220] | 67 | 44 | 187 | 187 |
| Public natural products | unseen: negative-only | 195 | 0.4949 | 0.5480 | +0.0531 | [+0.0186, +0.0890] | 50 | 26 | 64 | 75 |
| Public natural products | unseen: any negative (both + neg-only) | 637 | 0.5533 | 0.5758 | +0.0225 | [+0.0083, +0.0365] | 117 | 70 | 251 | 262 |
| Public natural products | never seen, no reference spectrum left | 35 | 0.5375 | 0.6119 | +0.0744 | [+0.0250, +0.1335] | 10 | 1 | 13 | 16 |
| Public natural products | never seen, no reference spectrum left, annotated answer | 35 | 0.5375 | 0.6119 | +0.0744 | [+0.0250, +0.1336] | 10 | 1 | 13 | 16 |
| Public natural products | never seen, no ref, annotated, any negative | 31 | 0.5733 | 0.6573 | +0.0840 | [+0.0297, +0.1516] | 10 | 1 | 13 | 16 |
