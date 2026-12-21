# CASMI 2022 table read `gate_fix2_read`

Table `/Users/dean/dev/mass-spec/.claude/worktrees/rankers-gate/build/rankers/casmidiag/rerank_casmi_top300.parquet` (md5 8818d0286c55b33eb10c0d3ece6174e4), condition class2, 392 new molecules; the exported models' orders with the one-guess-per-metric-key rule; commit 331d160-dirty.

| model | new | would-be A | would-be B | would-be 3 | AnalytiCon | eMolecules | mass < 348 | mass >= 348 |
|---|---|---|---|---|---|---|---|---|
| spectral_top300_prior | 0.3174 [0.2822, 0.3547] / 0.2015 / 0.6684 | 0.4508 [0.4001, 0.5026] / 0.2921 / 0.8663 | 0.1834 [0.1373, 0.2286] / 0.1099 / 0.478 | 0.0 [0.0, 0.0] / 0.0 / 0.0 | 0.2946 [0.2559, 0.3325] / 0.1791 / 0.6529 | 0.6038 [0.443, 0.7561] / 0.4828 / 0.8621 | 0.2273 [0.1719, 0.2881] / 0.1447 / 0.478 | 0.379 [0.3263, 0.429] / 0.2403 / 0.7983 |

MRR@25 [95 % bootstrap] / hit@1 / hit@25.

## spectral_top300_prior minus merge_rerank_combined3_regroup_top300 (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | -0.0136 [-0.0324, +0.0046] | 0.072 |
| would-be A | 202 | +0.0013 [-0.0305, +0.0308] | 0.536 |
| would-be B | 182 | -0.0308 [-0.0541, -0.0094] | 0.002 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | -0.0175 [-0.0364, +0.0008] | 0.032 |
| eMolecules | 29 | +0.0352 [-0.0153, +0.0946] | 0.895 |
| mass < 348 | 159 | +0.0131 [-0.0136, +0.0430] | 0.843 |
| mass >= 348 | 233 | -0.0319 [-0.0569, -0.0105] | 0.002 |

## spectral_top300_prior minus merge_rerank_combined3_regroup_top300_poolstruct (served)

| group | n | difference [95 %] | share positive |
|---|---|---|---|
| new | 392 | -0.0448 [-0.0640, -0.0246] | 0.0 |
| would-be A | 202 | -0.0159 [-0.0440, +0.0134] | 0.142 |
| would-be B | 182 | -0.0788 [-0.1067, -0.0526] | 0.0 |
| would-be 3 | 8 | +0.0000 [+0.0000, +0.0000] | 0.0 |
| AnalytiCon | 363 | -0.0494 [-0.0695, -0.0306] | 0.0 |
| eMolecules | 29 | +0.0133 [-0.0378, +0.0670] | 0.672 |
| mass < 348 | 159 | -0.0032 [-0.0304, +0.0263] | 0.458 |
| mass >= 348 | 233 | -0.0731 [-0.1012, -0.0487] | 0.0 |

