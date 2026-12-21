# Wider scope against TOP 100 (rankers/scope.py compare)

Code ff3dea9-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/rankers-scope/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

## combined3_top300@top300 - combined3_plain_dev@top100

**combined3_top300@top300 - combined3_plain_dev@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_top300@top300 | combined3_plain_dev@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9216 [0.8987, 0.9409] | 0.9260 [0.9046, 0.9433] |
| class2, would-be A | 379 | 0.8496 [0.8183, 0.8788] | 0.8529 [0.8185, 0.8811] |
| class2, would-be B | 230 | 0.8184 [0.7719, 0.8565] | 0.8152 [0.7675, 0.8529] |
| class2, regrouped would-be B | 220 | 0.4349 [0.3866, 0.4872] | 0.3744 [0.3254, 0.4262] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_top300@top300 - combined3_plain_dev@top100 | -0.0044 [-0.0139, +0.0050] | -0.0032 [-0.0151, +0.0093] | +0.0032 [-0.0146, +0.0220] | +0.0606 [+0.0396, +0.0843] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_top300@top300 - combined3_plain_dev@top100 | 0.0189 (485) | 0.0244 (379) | 0.0366 (230) | 0.0447 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_top300@top300 - combined3_plain_dev@top100 | -0.0017 [-0.0060, +0.0021] | +0.0043 [-0.0003, +0.0091] | +0.0104 [+0.0044, +0.0165] | +0.0164 [+0.0088, +0.0246] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | +0.0606 [0.0396, 0.0843] | yes |
| would-be A class2 >= -0.01 | -0.0032 | yes |
| class 1 (refs >= 1) >= -0.01 | -0.0044 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_top300@top300 0.4017, combined3_plain_dev@top100 0.3244; difference +0.0773 [+0.0513, +0.1025].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0017 [-0.0060, +0.0021] | +0.0043 [-0.0003, +0.0091] | +0.0104 [+0.0044, +0.0165] | +0.0164 [+0.0088, +0.0246] |
| resampled | -0.0017 [-0.0060, +0.0021] | +0.0060 [+0.0009, +0.0109] | +0.0137 [+0.0068, +0.0205] | +0.0215 [+0.0126, +0.0306] |
| mean of kept and resampled | -0.0017 [-0.0060, +0.0021] | +0.0052 [+0.0004, +0.0099] | +0.0120 [+0.0059, +0.0183] | +0.0189 [+0.0107, +0.0269] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | +0.0120 [0.0059, 0.0183] (mean of kept and resampled) | yes |
| would-be A class2 >= -0.03 | -0.0032 | yes |
| class 1 (refs >= 1) >= -0.03 | -0.0044 | yes |

First rule (for the record): met. Adopted under the amended rule: **yes**.

## combined3_regroup_top300@top300 - combined3_regroup@top100

**combined3_regroup_top300@top300 - combined3_regroup@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300@top300 | combined3_regroup@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9195 [0.8976, 0.9387] | 0.9186 [0.8970, 0.9364] |
| class2, would-be A | 379 | 0.8373 [0.8039, 0.8674] | 0.8290 [0.7950, 0.8594] |
| class2, would-be B | 230 | 0.7792 [0.7299, 0.8225] | 0.7595 [0.7116, 0.8056] |
| class2, regrouped would-be B | 220 | 0.5767 [0.5240, 0.6259] | 0.5359 [0.4791, 0.5876] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - combined3_regroup@top100 | +0.0009 [-0.0078, +0.0097] | +0.0082 [-0.0042, +0.0203] | +0.0197 [+0.0035, +0.0377] | +0.0408 [+0.0178, +0.0668] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - combined3_regroup@top100 | 0.0175 (485) | 0.0245 (379) | 0.0342 (230) | 0.0490 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - combined3_regroup@top100 | +0.0025 [-0.0019, +0.0064] | +0.0066 [+0.0017, +0.0114] | +0.0106 [+0.0043, +0.0173] | +0.0147 [+0.0062, +0.0235] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | +0.0408 [0.0178, 0.0668] | yes |
| would-be A class2 >= -0.01 | +0.0082 | yes |
| class 1 (refs >= 1) >= -0.01 | +0.0009 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300@top300 0.54, combined3_regroup@top100 0.4939; difference +0.0461 [+0.0241, +0.0717].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0025 [-0.0019, +0.0064] | +0.0066 [+0.0017, +0.0114] | +0.0106 [+0.0043, +0.0173] | +0.0147 [+0.0062, +0.0235] |
| resampled | +0.0025 [-0.0019, +0.0064] | +0.0071 [+0.0022, +0.0120] | +0.0117 [+0.0050, +0.0184] | +0.0163 [+0.0077, +0.0253] |
| mean of kept and resampled | +0.0025 [-0.0019, +0.0064] | +0.0068 [+0.0020, +0.0116] | +0.0112 [+0.0048, +0.0176] | +0.0155 [+0.0073, +0.0239] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | +0.0112 [0.0048, 0.0176] (mean of kept and resampled) | yes |
| would-be A class2 >= -0.03 | +0.0082 | yes |
| class 1 (refs >= 1) >= -0.03 | +0.0009 | yes |

First rule (for the record): met. Adopted under the amended rule: **yes**.

## combined3_regroup_top300@top300 - combined3_plain_dev@top100

**combined3_regroup_top300@top300 - combined3_plain_dev@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300@top300 | combined3_plain_dev@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9195 [0.8976, 0.9387] | 0.9260 [0.9046, 0.9433] |
| class2, would-be A | 379 | 0.8373 [0.8039, 0.8674] | 0.8529 [0.8185, 0.8811] |
| class2, would-be B | 230 | 0.7792 [0.7299, 0.8225] | 0.8152 [0.7675, 0.8529] |
| class2, regrouped would-be B | 220 | 0.5767 [0.5240, 0.6259] | 0.3744 [0.3254, 0.4262] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - combined3_plain_dev@top100 | -0.0065 [-0.0166, +0.0042] | -0.0156 [-0.0309, +0.0000] | -0.0360 [-0.0593, -0.0124] | +0.2024 [+0.1693, +0.2398] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - combined3_plain_dev@top100 | 0.0208 (485) | 0.0309 (379) | 0.0469 (230) | 0.0705 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - combined3_plain_dev@top100 | -0.0056 [-0.0109, -0.0008] | +0.0146 [+0.0075, +0.0206] | +0.0349 [+0.0251, +0.0436] | +0.0551 [+0.0424, +0.0679] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | +0.2024 [0.1693, 0.2398] | yes |
| would-be A class2 >= -0.01 | -0.0156 | no |
| class 1 (refs >= 1) >= -0.01 | -0.0065 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300@top300 0.54, combined3_plain_dev@top100 0.3244; difference +0.2156 [+0.1806, +0.2543].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0056 [-0.0109, -0.0008] | +0.0146 [+0.0075, +0.0206] | +0.0349 [+0.0251, +0.0436] | +0.0551 [+0.0424, +0.0679] |
| resampled | -0.0056 [-0.0109, -0.0008] | +0.0160 [+0.0091, +0.0223] | +0.0375 [+0.0280, +0.0465] | +0.0591 [+0.0463, +0.0715] |
| mean of kept and resampled | -0.0056 [-0.0109, -0.0008] | +0.0153 [+0.0083, +0.0213] | +0.0362 [+0.0266, +0.0448] | +0.0571 [+0.0443, +0.0688] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | +0.0362 [0.0266, 0.0448] (mean of kept and resampled) | yes |
| would-be A class2 >= -0.03 | -0.0156 | yes |
| class 1 (refs >= 1) >= -0.03 | -0.0065 | yes |

First rule (for the record): not met. Adopted under the amended rule: **yes**.

