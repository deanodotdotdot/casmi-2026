# CASMI 2022 table read `gate_fix1_read`

Table `/Users/dean/dev/mass-spec/.claude/worktrees/rankers-gate/build/rankers/casmidiag/rerank_casmi_top300.parquet` (md5 8818d0286c55b33eb10c0d3ece6174e4), condition class2, 392 new molecules; the exported models' orders with the one-guess-per-metric-key rule; commit 298dfe1.

| model | new | would-be A | would-be B | would-be 3 | AnalytiCon | eMolecules | mass < 348 | mass >= 348 |
|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_gate | 0.347 [0.311, 0.3837] / 0.2245 / 0.7143 | 0.4647 [0.4117, 0.5193] / 0.3119 / 0.8812 | 0.2316 [0.184, 0.2816] / 0.1374 / 0.5604 | 0.0 [0.0, 0.0] / 0.0 / 0.0 | 0.329 [0.2883, 0.3676] / 0.2094 / 0.7025 | 0.573 [0.4131, 0.7196] / 0.4138 / 0.8621 | 0.224 [0.172, 0.2794] / 0.1321 / 0.5157 | 0.4309 [0.3807, 0.4824] / 0.2876 / 0.8498 |

MRR@25 [95 % bootstrap] / hit@1 / hit@25.

## combined3_regroup_top300_poolstruct_gate minus merge_rerank_combined3_regroup_top300 (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | +0.0159 [+0.0061, +0.0257] | 1.0 |
| would-be A | 202 | +0.0152 [-0.0002, +0.0318] | 0.974 |
| would-be B | 182 | +0.0175 [+0.0052, +0.0328] | 0.999 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | +0.0169 [+0.0068, +0.0278] | 1.0 |
| eMolecules | 29 | +0.0043 [-0.0042, +0.0172] | 0.713 |
| mass < 348 | 159 | +0.0099 [+0.0008, +0.0209] | 0.985 |
| mass >= 348 | 233 | +0.0201 [+0.0061, +0.0357] | 0.998 |

## combined3_regroup_top300_poolstruct_gate minus merge_rerank_combined3_regroup_top300_poolstruct (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | -0.0152 [-0.0288, -0.0009] | 0.022 |
| would-be A | 202 | -0.0020 [-0.0219, +0.0180] | 0.447 |
| would-be B | 182 | -0.0305 [-0.0483, -0.0125] | 0.001 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | -0.0150 [-0.0300, -0.0008] | 0.021 |
| eMolecules | 29 | -0.0175 [-0.0595, +0.0101] | 0.197 |
| mass < 348 | 159 | -0.0064 [-0.0165, +0.0017] | 0.073 |
| mass >= 348 | 233 | -0.0212 [-0.0440, +0.0004] | 0.031 |

