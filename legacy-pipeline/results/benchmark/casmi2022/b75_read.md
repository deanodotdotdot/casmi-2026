# CASMI 2022 table read `b75_read`

Table `/Users/dean/dev/mass-spec/.claude/worktrees/casmi-diagnostics/build/rankers/casmidiag/rerank_casmi_top300_b75.parquet` (md5 1e17ac73abca5905504373697f5d93db), condition class2, 392 new molecules; the exported models' orders with the one-guess-per-metric-key rule; commit 67c6147-dirty.

| model | new | would-be A | would-be B | would-be 3 | AnalytiCon | eMolecules | mass < 348 | mass >= 348 |
|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_b75 | 0.3556 [0.3192, 0.395] / 0.2321 / 0.7066 | 0.4684 [0.4161, 0.5213] / 0.3218 / 0.8614 | 0.246 [0.1965, 0.2966] / 0.1429 / 0.5659 | 0.0 [0.0, 0.0] / 0.0 / 0.0 | 0.3378 [0.298, 0.3753] / 0.2149 / 0.6942 | 0.5786 [0.4161, 0.7342] / 0.4483 / 0.8621 | 0.2387 [0.1821, 0.2987] / 0.1572 / 0.4906 | 0.4354 [0.385, 0.4852] / 0.2833 / 0.8541 |

MRR@25 [95 % bootstrap] / hit@1 / hit@25.

## combined3_regroup_top300_b75 minus merge_rerank_combined3_regroup_top300 (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0245 [+0.0112, +0.0384] | 1.0 |
| would-be A | 202 | +0.0189 [-0.0035, +0.0400] | 0.955 |
| would-be B | 182 | +0.0319 [+0.0146, +0.0508] | 1.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0257 [+0.0118, +0.0412] | 1.0 |
| eMolecules | 29 | +0.0099 [-0.0595, +0.0762] | 0.598 |
| mass < 348 | 159 | +0.0245 [+0.0067, +0.0448] | 0.997 |
| mass >= 348 | 233 | +0.0246 [+0.0053, +0.0451] | 0.991 |

## combined3_regroup_top300_b75 minus merge_rerank_combined3_regroup_top300_poolstruct (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | -0.0066 [-0.0214, +0.0093] | 0.2 |
| would-be A | 202 | +0.0017 [-0.0201, +0.0228] | 0.57 |
| would-be B | 182 | -0.0161 [-0.0373, +0.0035] | 0.064 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | -0.0062 [-0.0225, +0.0081] | 0.233 |
| eMolecules | 29 | -0.0119 [-0.0778, +0.0435] | 0.348 |
| mass < 348 | 159 | +0.0082 [-0.0081, +0.0272] | 0.821 |
| mass >= 348 | 233 | -0.0167 [-0.0387, +0.0044] | 0.065 |

