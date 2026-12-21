# CASMI 2022 table read `tables_check`

Table `/Users/dean/dev/mass-spec/.claude/worktrees/casmi-diagnostics/build/rankers/casmidiag/rerank_casmi_top300.parquet` (md5 8818d0286c55b33eb10c0d3ece6174e4), condition class2, 392 new molecules; the exported models' orders with the one-guess-per-metric-key rule; commit 8674a4a-dirty.

| model | new | would-be A | would-be B | would-be 3 | AnalytiCon | eMolecules | mass < 348 | mass >= 348 |
|---|---|---|---|---|---|---|---|---|
| merge_rerank_combined3_regroup_top300 | 0.3311 [0.296, 0.3685] / 0.2041 / 0.6913 | 0.4495 [0.3994, 0.5039] / 0.2921 / 0.8614 | 0.2142 [0.1682, 0.2618] / 0.1154 / 0.533 | 0.0 [0.0, 0.0] / 0.0 / 0.0 | 0.3121 [0.2727, 0.3485] / 0.1873 / 0.6777 | 0.5687 [0.4093, 0.7161] / 0.4138 / 0.8621 | 0.2142 [0.1615, 0.269] / 0.1195 / 0.4717 | 0.4108 [0.3605, 0.4618] / 0.2618 / 0.8412 |
| merge_rerank_combined3_regroup_top300_poolstruct | 0.3622 [0.3244, 0.4016] / 0.2398 / 0.7219 | 0.4667 [0.4139, 0.5187] / 0.3218 / 0.8861 | 0.2622 [0.2114, 0.3155] / 0.1593 / 0.5714 | 0.0 [0.0, 0.0] / 0.0 / 0.0 | 0.344 [0.3028, 0.3832] / 0.2231 / 0.7107 | 0.5905 [0.4267, 0.7457] / 0.4483 / 0.8621 | 0.2305 [0.1779, 0.2884] / 0.1384 / 0.522 | 0.4521 [0.4001, 0.5009] / 0.309 / 0.8584 |

MRR@25 [95 % bootstrap] / hit@1 / hit@25.

## merge_rerank_combined3_regroup_top300 minus merge_rerank_combined3_regroup_top300 (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0000 [+0.0000, +0.0000] | 1.0 |
| would-be A | 202 | +0.0000 [+0.0000, +0.0000] | 1.0 |
| would-be B | 182 | +0.0000 [+0.0000, +0.0000] | 1.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0000 [+0.0000, +0.0000] | 1.0 |
| eMolecules | 29 | +0.0000 [+0.0000, +0.0000] | 0.873 |
| mass < 348 | 159 | +0.0000 [+0.0000, +0.0000] | 1.0 |
| mass >= 348 | 233 | +0.0000 [+0.0000, +0.0000] | 1.0 |

## merge_rerank_combined3_regroup_top300 minus merge_rerank_combined3_regroup_top300_poolstruct (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | -0.0311 [-0.0454, -0.0169] | 0.0 |
| would-be A | 202 | -0.0172 [-0.0386, +0.0031] | 0.055 |
| would-be B | 182 | -0.0480 [-0.0683, -0.0291] | 0.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | -0.0319 [-0.0478, -0.0178] | 0.0 |
| eMolecules | 29 | -0.0219 [-0.0650, +0.0094] | 0.129 |
| mass < 348 | 159 | -0.0163 [-0.0305, -0.0031] | 0.003 |
| mass >= 348 | 233 | -0.0413 [-0.0638, -0.0188] | 0.0 |

## merge_rerank_combined3_regroup_top300: table against the served read

0 of 392 molecules differ (table MRR 0.3311, served 0.3311).

## merge_rerank_combined3_regroup_top300_poolstruct minus merge_rerank_combined3_regroup_top300 (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0311 [+0.0169, +0.0454] | 1.0 |
| would-be A | 202 | +0.0172 [-0.0031, +0.0386] | 0.945 |
| would-be B | 182 | +0.0480 [+0.0291, +0.0683] | 1.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0319 [+0.0178, +0.0478] | 1.0 |
| eMolecules | 29 | +0.0219 [-0.0094, +0.0650] | 0.871 |
| mass < 348 | 159 | +0.0163 [+0.0031, +0.0305] | 0.997 |
| mass >= 348 | 233 | +0.0413 [+0.0188, +0.0638] | 1.0 |

## merge_rerank_combined3_regroup_top300_poolstruct minus merge_rerank_combined3_regroup_top300_poolstruct (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0000 [+0.0000, +0.0000] | 1.0 |
| would-be A | 202 | +0.0000 [+0.0000, +0.0000] | 1.0 |
| would-be B | 182 | +0.0000 [+0.0000, +0.0000] | 1.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0000 [+0.0000, +0.0000] | 1.0 |
| eMolecules | 29 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| mass < 348 | 159 | +0.0000 [+0.0000, +0.0000] | 1.0 |
| mass >= 348 | 233 | +0.0000 [+0.0000, +0.0000] | 1.0 |

## merge_rerank_combined3_regroup_top300_poolstruct: table against the served read

0 of 392 molecules differ (table MRR 0.3622, served 0.3622).

