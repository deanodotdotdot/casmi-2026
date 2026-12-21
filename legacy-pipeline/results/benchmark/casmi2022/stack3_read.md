# CASMI 2022 table read `stack3_read`

Table `/Users/dean/dev/mass-spec/.claude/worktrees/rankers-stack3/build/rankers/casmidiag/rerank_casmi_top300_b75.parquet` (md5 1e17ac73abca5905504373697f5d93db), condition class2, 392 new molecules; the exported models' orders with the one-guess-per-metric-key rule; commit f9eea31.

| model | new | would-be A | would-be B | would-be 3 | AnalytiCon | eMolecules | mass < 348 | mass >= 348 |
|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2 | 0.3523 [0.3166, 0.3905] / 0.2219 / 0.7143 | 0.472 [0.4204, 0.5286] / 0.3119 / 0.8812 | 0.2349 [0.1881, 0.2856] / 0.1319 / 0.5604 | 0.0 [0.0, 0.0] / 0.0 / 0.0 | 0.3332 [0.2948, 0.3721] / 0.2039 / 0.7025 | 0.5906 [0.4205, 0.743] / 0.4483 / 0.8621 | 0.2254 [0.173, 0.2801] / 0.1321 / 0.5094 | 0.4389 [0.3887, 0.4869] / 0.2833 / 0.8541 |

MRR@25 [95 % bootstrap] / hit@1 / hit@25.

## combined3_regroup_top300_b75_poolstruct_glacier2 minus merge_rerank_combined3_regroup_top300 (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0212 [+0.0097, +0.0339] | 1.0 |
| would-be A | 202 | +0.0224 [+0.0043, +0.0406] | 0.992 |
| would-be B | 182 | +0.0208 [+0.0072, +0.0364] | 1.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0211 [+0.0094, +0.0332] | 1.0 |
| eMolecules | 29 | +0.0220 [-0.0087, +0.0660] | 0.868 |
| mass < 348 | 159 | +0.0112 [-0.0045, +0.0287] | 0.915 |
| mass >= 348 | 233 | +0.0280 [+0.0132, +0.0431] | 1.0 |

## combined3_regroup_top300_b75_poolstruct_glacier2 minus merge_rerank_combined3_regroup_top300_poolstruct (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | -0.0099 [-0.0235, +0.0044] | 0.096 |
| would-be A | 202 | +0.0053 [-0.0133, +0.0261] | 0.695 |
| would-be B | 182 | -0.0272 [-0.0463, -0.0098] | 0.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | -0.0107 [-0.0253, +0.0040] | 0.09 |
| eMolecules | 29 | +0.0001 [-0.0200, +0.0230] | 0.454 |
| mass < 348 | 159 | -0.0051 [-0.0193, +0.0095] | 0.242 |
| mass >= 348 | 233 | -0.0132 [-0.0341, +0.0087] | 0.113 |

## combined3_regroup_top300_b75_poolstruct_glacier2 minus combined3_regroup_top300_b75 (recorded table read)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | -0.0033 [-0.0173, +0.0104] | 0.325 |
| would-be A | 202 | +0.0035 [-0.0140, +0.0230] | 0.658 |
| would-be B | 182 | -0.0111 [-0.0294, +0.0063] | 0.115 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | -0.0046 [-0.0184, +0.0095] | 0.247 |
| eMolecules | 29 | +0.0120 [-0.0426, +0.0758] | 0.661 |
| mass < 348 | 159 | -0.0133 [-0.0349, +0.0062] | 0.099 |
| mass >= 348 | 233 | +0.0034 [-0.0141, +0.0220] | 0.635 |

## combined3_regroup_top300_b75_poolstruct_glacier2 minus merge_rerank_combined3_regroup_top300_glacier2 (recorded table read)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0088 [-0.0038, +0.0209] | 0.907 |
| would-be A | 202 | +0.0062 [-0.0115, +0.0249] | 0.761 |
| would-be B | 182 | +0.0120 [-0.0031, +0.0274] | 0.943 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0064 [-0.0062, +0.0181] | 0.851 |
| eMolecules | 29 | +0.0389 [-0.0046, +0.0945] | 0.95 |
| mass < 348 | 159 | -0.0002 [-0.0149, +0.0169] | 0.495 |
| mass >= 348 | 233 | +0.0149 [-0.0016, +0.0311] | 0.954 |

