# CASMI 2022 table read `glacier2_read`

Table `/Users/dean/dev/mass-spec/.claude/worktrees/casmi-diagnostics/build/rankers/casmidiag/rerank_casmi_top300.parquet` (md5 8818d0286c55b33eb10c0d3ece6174e4), condition class2, 392 new molecules; the exported models' orders with the one-guess-per-metric-key rule; commit b1d8682.

| model | new | would-be A | would-be B | would-be 3 | AnalytiCon | eMolecules | mass < 348 | mass >= 348 |
|---|---|---|---|---|---|---|---|---|
| merge_rerank_combined3_regroup_top300_glacier2 | 0.3435 [0.3089, 0.3818] / 0.2168 / 0.7092 | 0.4658 [0.416, 0.5159] / 0.3119 / 0.8762 | 0.2229 [0.1765, 0.2708] / 0.1209 / 0.5549 | 0.0 [0.0, 0.0] / 0.0 / 0.0 | 0.3269 [0.2877, 0.3659] / 0.2039 / 0.697 | 0.5517 [0.3988, 0.6989] / 0.3793 / 0.8621 | 0.2256 [0.1712, 0.2817] / 0.1384 / 0.4969 | 0.424 [0.3721, 0.473] / 0.2704 / 0.8541 |

MRR@25 [95 % bootstrap] / hit@1 / hit@25.

## merge_rerank_combined3_regroup_top300_glacier2 minus merge_rerank_combined3_regroup_top300 (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0124 [+0.0024, +0.0234] | 0.993 |
| would-be A | 202 | +0.0163 [+0.0006, +0.0326] | 0.978 |
| would-be B | 182 | +0.0087 [-0.0042, +0.0239] | 0.913 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0148 [+0.0040, +0.0262] | 0.995 |
| eMolecules | 29 | -0.0169 [-0.0517, +0.0009] | 0.307 |
| mass < 348 | 159 | +0.0114 [+0.0018, +0.0246] | 0.995 |
| mass >= 348 | 233 | +0.0132 [-0.0023, +0.0287] | 0.956 |

## merge_rerank_combined3_regroup_top300_glacier2 minus merge_rerank_combined3_regroup_top300_poolstruct (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | -0.0187 [-0.0346, -0.0033] | 0.01 |
| would-be A | 202 | -0.0009 [-0.0216, +0.0194] | 0.466 |
| would-be B | 182 | -0.0393 [-0.0612, -0.0175] | 0.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | -0.0171 [-0.0333, -0.0006] | 0.021 |
| eMolecules | 29 | -0.0388 [-0.0931, +0.0040] | 0.045 |
| mass < 348 | 159 | -0.0049 [-0.0167, +0.0065] | 0.206 |
| mass >= 348 | 233 | -0.0281 [-0.0521, -0.0026] | 0.015 |

