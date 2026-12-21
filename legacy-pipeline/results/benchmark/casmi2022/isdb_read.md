# CASMI 2022 table read `isdb_read`

Table `/Users/dean/dev/mass-spec/.claude/worktrees/rankers-isdb/build/rankers/casmidiag/rerank_casmi_top300.parquet` (md5 8818d0286c55b33eb10c0d3ece6174e4), condition class2, 392 new molecules; the exported models' orders with the one-guess-per-metric-key rule; commit df2baf0-dirty.

| model | new | would-be A | would-be B | would-be 3 | AnalytiCon | eMolecules | mass < 348 | mass >= 348 |
|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_isdb | 0.3653 [0.3278, 0.4031] / 0.2398 / 0.7168 | 0.4783 [0.4279, 0.5358] / 0.3317 / 0.8812 | 0.2559 [0.2083, 0.3045] / 0.1484 / 0.5659 | 0.0 [0.0, 0.0] / 0.0 / 0.0 | 0.3498 [0.3108, 0.3877] / 0.2259 / 0.7052 | 0.5589 [0.3954, 0.7127] / 0.4138 / 0.8621 | 0.2397 [0.1862, 0.298] / 0.1447 / 0.5283 | 0.4509 [0.3994, 0.5002] / 0.3047 / 0.8455 |

MRR@25 [95 % bootstrap] / hit@1 / hit@25.

## combined3_regroup_top300_poolstruct_isdb minus merge_rerank_combined3_regroup_top300 (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0342 [+0.0202, +0.0482] | 1.0 |
| would-be A | 202 | +0.0287 [+0.0071, +0.0523] | 0.996 |
| would-be B | 182 | +0.0417 [+0.0246, +0.0609] | 1.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0377 [+0.0228, +0.0532] | 1.0 |
| eMolecules | 29 | -0.0097 [-0.0796, +0.0498] | 0.416 |
| mass < 348 | 159 | +0.0255 [+0.0115, +0.0406] | 1.0 |
| mass >= 348 | 233 | +0.0401 [+0.0191, +0.0627] | 0.999 |

## combined3_regroup_top300_poolstruct_isdb minus merge_rerank_combined3_regroup_top300_poolstruct (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0030 [-0.0115, +0.0158] | 0.683 |
| would-be A | 202 | +0.0116 [-0.0089, +0.0328] | 0.87 |
| would-be B | 182 | -0.0063 [-0.0221, +0.0090] | 0.187 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0058 [-0.0071, +0.0179] | 0.824 |
| eMolecules | 29 | -0.0316 [-0.0920, +0.0046] | 0.084 |
| mass < 348 | 159 | +0.0092 [+0.0006, +0.0196] | 0.979 |
| mass >= 348 | 233 | -0.0012 [-0.0210, +0.0198] | 0.468 |

