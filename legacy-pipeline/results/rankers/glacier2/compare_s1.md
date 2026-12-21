# Wider scope against TOP 100 (rankers/scope.py compare)

Code 896e144-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/glacier-conditions/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/glacier2/compare.py --pair combined3_regroup_top300_glacier2 300 combined3_regroup_top300 300 --pair combined3_regroup_top300_glacier2r 300 combined3_regroup_top300 300 --name compare_s1`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_glacier2@top300 - combined3_regroup_top300@top300 | +0.0095 [+0.0012, +0.0182] | +0.0016 [-0.0065, +0.0086] | +0.0018 [-0.0117, +0.0161] | +0.0151 [-0.0010, +0.0324] | +0.0020 [-0.0162, +0.0195] | +0.0022 [-0.0002, +0.0049] | +0.0031 [+0.0002, +0.0063] | +0.0040 [+0.0001, +0.0083] | +0.0048 [-0.0004, +0.0103] |
| combined3_regroup_top300_glacier2r@top300 - combined3_regroup_top300@top300 | +0.0063 [+0.0018, +0.0126] | -0.0027 [-0.0112, +0.0049] | +0.0067 [-0.0057, +0.0199] | +0.0070 [-0.0089, +0.0252] | +0.0029 [-0.0139, +0.0223] | +0.0004 [-0.0020, +0.0031] | +0.0009 [-0.0021, +0.0042] | +0.0014 [-0.0029, +0.0058] | +0.0019 [-0.0039, +0.0076] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_glacier2@top300 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_glacier2 `predict/rerank_model_combined3_regroup_top300_glacier2.json` (md5 `1036c95ff1b33e2f11992ce78edf9f75`, TOP 300); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

**combined3_regroup_top300_glacier2@top300 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_glacier2@top300 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9290 [0.9087, 0.9469] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8388 [0.8055, 0.8691] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7810 [0.7334, 0.8231] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.5919 [0.5391, 0.6438] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_glacier2@top300 - combined3_regroup_top300@top300 | +0.0095 [+0.0012, +0.0182] | +0.0016 [-0.0065, +0.0086] | +0.0018 [-0.0117, +0.0161] | +0.0151 [-0.0010, +0.0324] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_glacier2@top300 - combined3_regroup_top300@top300 | 0.0170 (485) | 0.0151 (379) | 0.0278 (230) | 0.0334 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_glacier2@top300 - combined3_regroup_top300@top300 | +0.0022 [-0.0002, +0.0049] | +0.0038 [+0.0008, +0.0070] | +0.0053 [+0.0014, +0.0098] | +0.0068 [+0.0017, +0.0127] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | +0.0151 [-0.001, 0.0324] | no |
| would-be A class2 >= -0.01 | +0.0016 | yes |
| class 1 (refs >= 1) >= -0.01 | +0.0095 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_glacier2@top300 0.542, combined3_regroup_top300@top300 0.54; difference +0.0020 [-0.0162, +0.0195].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0022 [-0.0002, +0.0049] | +0.0038 [+0.0008, +0.0070] | +0.0053 [+0.0014, +0.0098] | +0.0068 [+0.0017, +0.0127] |
| resampled | +0.0022 [-0.0002, +0.0049] | +0.0024 [-0.0006, +0.0057] | +0.0027 [-0.0017, +0.0070] | +0.0029 [-0.0030, +0.0086] |
| mean of kept and resampled | +0.0022 [-0.0002, +0.0049] | +0.0031 [+0.0002, +0.0063] | +0.0040 [+0.0001, +0.0083] | +0.0048 [-0.0004, +0.0103] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | +0.0040 [0.0001, 0.0083] (mean of kept and resampled) | yes |
| would-be A class2 >= -0.03 | +0.0016 | yes |
| class 1 (refs >= 1) >= -0.03 | +0.0095 | yes |

First rule (for the record): not met. Adopted under the amended rule: **yes**.

## combined3_regroup_top300_glacier2r@top300 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_glacier2r `predict/rerank_model_combined3_regroup_top300_glacier2r.json` (md5 `b21690dc7a4b8a3dc96e78cabda8021d`, TOP 300); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

**combined3_regroup_top300_glacier2r@top300 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_glacier2r@top300 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9258 [0.9043, 0.9443] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8345 [0.7999, 0.8648] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7859 [0.7371, 0.8277] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.5838 [0.5305, 0.6357] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_glacier2r@top300 - combined3_regroup_top300@top300 | +0.0063 [+0.0018, +0.0126] | -0.0027 [-0.0112, +0.0049] | +0.0067 [-0.0057, +0.0199] | +0.0070 [-0.0089, +0.0252] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_glacier2r@top300 - combined3_regroup_top300@top300 | 0.0108 (485) | 0.0161 (379) | 0.0256 (230) | 0.0341 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_glacier2r@top300 - combined3_regroup_top300@top300 | +0.0004 [-0.0020, +0.0031] | +0.0011 [-0.0020, +0.0043] | +0.0018 [-0.0026, +0.0063] | +0.0025 [-0.0034, +0.0086] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | +0.0070 [-0.0089, 0.0252] | no |
| would-be A class2 >= -0.01 | -0.0027 | yes |
| class 1 (refs >= 1) >= -0.01 | +0.0063 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_glacier2r@top300 0.5429, combined3_regroup_top300@top300 0.54; difference +0.0029 [-0.0139, +0.0223].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0004 [-0.0020, +0.0031] | +0.0011 [-0.0020, +0.0043] | +0.0018 [-0.0026, +0.0063] | +0.0025 [-0.0034, +0.0086] |
| resampled | +0.0004 [-0.0020, +0.0031] | +0.0007 [-0.0023, +0.0039] | +0.0010 [-0.0034, +0.0055] | +0.0013 [-0.0047, +0.0073] |
| mean of kept and resampled | +0.0004 [-0.0020, +0.0031] | +0.0009 [-0.0021, +0.0042] | +0.0014 [-0.0029, +0.0058] | +0.0019 [-0.0039, +0.0076] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | +0.0014 [-0.0029, 0.0058] (mean of kept and resampled) | no |
| would-be A class2 >= -0.03 | -0.0027 | yes |
| class 1 (refs >= 1) >= -0.03 | +0.0063 | yes |

First rule (for the record): not met. Adopted under the amended rule: **no**.

