# CASMI 2022 table read `formula_read`

Table `/Users/dean/dev/mass-spec/.claude/worktrees/rankers-formula/build/rankers/casmidiag/rerank_casmi_top300.parquet` (md5 8818d0286c55b33eb10c0d3ece6174e4), condition class2, 392 new molecules; the exported models' orders with the one-guess-per-metric-key rule; commit 77b81d6-dirty.

| model | new | would-be A | would-be B | would-be 3 | AnalytiCon | eMolecules | mass < 348 | mass >= 348 |
|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_formula | 0.3564 [0.3219, 0.3941] / 0.2245 / 0.7143 | 0.452 [0.3998, 0.5044] / 0.297 / 0.8663 | 0.2658 [0.2166, 0.3157] / 0.1538 / 0.5769 | 0.0 [0.0, 0.0] / 0.0 / 0.0 | 0.3399 [0.3012, 0.3787] / 0.2094 / 0.7025 | 0.5623 [0.4022, 0.7195] / 0.4138 / 0.8621 | 0.2275 [0.1756, 0.2835] / 0.1321 / 0.5157 | 0.4443 [0.3945, 0.4952] / 0.2876 / 0.8498 |

MRR@25 [95 % bootstrap] / hit@1 / hit@25.

## combined3_regroup_top300_poolstruct_formula minus merge_rerank_combined3_regroup_top300 (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0253 [+0.0105, +0.0411] | 1.0 |
| would-be A | 202 | +0.0025 [-0.0193, +0.0246] | 0.586 |
| would-be B | 182 | +0.0517 [+0.0320, +0.0724] | 1.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0278 [+0.0124, +0.0439] | 1.0 |
| eMolecules | 29 | -0.0063 [-0.0667, +0.0489] | 0.436 |
| mass < 348 | 159 | +0.0133 [+0.0020, +0.0263] | 0.991 |
| mass >= 348 | 233 | +0.0334 [+0.0081, +0.0571] | 0.996 |

## combined3_regroup_top300_poolstruct_formula minus merge_rerank_combined3_regroup_top300_poolstruct (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | -0.0059 [-0.0176, +0.0047] | 0.143 |
| would-be A | 202 | -0.0146 [-0.0323, +0.0019] | 0.045 |
| would-be B | 182 | +0.0036 [-0.0097, +0.0152] | 0.718 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | -0.0041 [-0.0144, +0.0070] | 0.227 |
| eMolecules | 29 | -0.0282 [-0.0797, +0.0028] | 0.066 |
| mass < 348 | 159 | -0.0030 [-0.0122, +0.0047] | 0.283 |
| mass >= 348 | 233 | -0.0078 [-0.0242, +0.0083] | 0.197 |

