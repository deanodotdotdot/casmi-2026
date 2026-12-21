# Wider scope against TOP 100 (rankers/scope.py compare)

Code 9c52c77-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/rankers-scope500/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair combined3_regroup_top500_poolstruct 500 combined3_regroup_top300_poolstruct 300 --pair combined3_regroup_top500_poolstruct 500 combined3_regroup_top300 300 --oof combined3_regroup_top500_poolstruct=build/rankers/scope/oof_combined3_regroup_top500_poolstruct.parquet --oof combined3_regroup_top300_poolstruct=build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet --oof combined3_regroup_top300=build/rankers/scope/oof_combined3_regroup_top300.parquet --name compare_top500 --out-dir results/rankers/scope500`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300_poolstruct@top300 | -0.0020 [-0.0112, +0.0073] | -0.0053 [-0.0156, +0.0051] | -0.0064 [-0.0233, +0.0105] | +0.0027 [-0.0153, +0.0202] | +0.0014 [-0.0182, +0.0221] | -0.0018 [-0.0059, +0.0019] | -0.0016 [-0.0060, +0.0027] | -0.0014 [-0.0069, +0.0038] | -0.0012 [-0.0080, +0.0053] |
| combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300@top300 | -0.0066 [-0.0164, +0.0028] | +0.0045 [-0.0054, +0.0151] | -0.0267 [-0.0480, -0.0079] | +0.0312 [+0.0092, +0.0535] | +0.0431 [+0.0204, +0.0675] | -0.0000 [-0.0037, +0.0036] | +0.0037 [-0.0004, +0.0081] | +0.0074 [+0.0017, +0.0135] | +0.0111 [+0.0037, +0.0192] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300_poolstruct@top300

Models: combined3_regroup_top500_poolstruct `predict/rerank_model_combined3_regroup_top500_poolstruct.json` (md5 `1647f3cdf2dcc60a09ee41a9cdf2842d`, TOP 500); combined3_regroup_top300_poolstruct `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`, TOP 300).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 +0.0035 [-0.0021, +0.0090], class1 +0.0036 [-0.0055, +0.0125], class2 +0.0069 [-0.0046, +0.0188].

Tier 2 out of fold, regrouped lists (n = 682): class2 -0.0148 [-0.0281, -0.0012].

**combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300_poolstruct@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top500_poolstruct@top500 | combined3_regroup_top300_poolstruct@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9129 [0.8885, 0.9332] | 0.9148 [0.8917, 0.9341] |
| class2, would-be A | 379 | 0.8417 [0.8087, 0.8731] | 0.8470 [0.8154, 0.8770] |
| class2, would-be B | 230 | 0.7525 [0.7050, 0.7964] | 0.7589 [0.7111, 0.8043] |
| class2, regrouped would-be B | 220 | 0.6079 [0.5545, 0.6584] | 0.6052 [0.5517, 0.6567] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300_poolstruct@top300 | -0.0020 [-0.0112, +0.0073] | -0.0053 [-0.0156, +0.0051] | -0.0064 [-0.0233, +0.0105] | +0.0027 [-0.0153, +0.0202] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300_poolstruct@top300 | 0.0185 (485) | 0.0207 (379) | 0.0338 (230) | 0.0355 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300_poolstruct@top300 | -0.0018 [-0.0059, +0.0019] | -0.0016 [-0.0060, +0.0028] | -0.0013 [-0.0068, +0.0039] | -0.0010 [-0.0077, +0.0054] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | +0.0027 [-0.0153, 0.0202] | no |
| would-be A class2 >= -0.01 | -0.0053 | yes |
| class 1 (refs >= 1) >= -0.01 | -0.0020 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top500_poolstruct@top500 0.5831, combined3_regroup_top300_poolstruct@top300 0.5817; difference +0.0014 [-0.0182, +0.0221].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0018 [-0.0059, +0.0019] | -0.0016 [-0.0060, +0.0028] | -0.0013 [-0.0068, +0.0039] | -0.0010 [-0.0077, +0.0054] |
| resampled | -0.0018 [-0.0059, +0.0019] | -0.0017 [-0.0062, +0.0027] | -0.0016 [-0.0072, +0.0039] | -0.0014 [-0.0085, +0.0057] |
| mean of kept and resampled | -0.0018 [-0.0059, +0.0019] | -0.0016 [-0.0060, +0.0027] | -0.0014 [-0.0069, +0.0038] | -0.0012 [-0.0080, +0.0053] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | -0.0014 [-0.0069, 0.0038] (mean of kept and resampled) | no |
| would-be A class2 >= -0.03 | -0.0053 | yes |
| class 1 (refs >= 1) >= -0.03 | -0.0020 | yes |

First rule (for the record): not met. Adopted under the amended rule: **no**.

## combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300@top300

Models: combined3_regroup_top500_poolstruct `predict/rerank_model_combined3_regroup_top500_poolstruct.json` (md5 `1647f3cdf2dcc60a09ee41a9cdf2842d`, TOP 500); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 +0.0010 [-0.0054, +0.0076], class1 +0.0058 [-0.0034, +0.0154], class2 -0.0004 [-0.0145, +0.0140].

Tier 2 out of fold, regrouped lists (n = 682): class2 +0.0133 [+0.0030, +0.0249].

**combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top500_poolstruct@top500 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9129 [0.8885, 0.9332] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8417 [0.8087, 0.8731] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7525 [0.7050, 0.7964] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.6079 [0.5545, 0.6584] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300@top300 | -0.0066 [-0.0164, +0.0028] | +0.0045 [-0.0054, +0.0151] | -0.0267 [-0.0480, -0.0079] | +0.0312 [+0.0092, +0.0535] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300@top300 | 0.0192 (485) | 0.0205 (379) | 0.0401 (230) | 0.0443 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top500_poolstruct@top500 - combined3_regroup_top300@top300 | -0.0000 [-0.0037, +0.0036] | +0.0031 [-0.0012, +0.0076] | +0.0062 [+0.0005, +0.0123] | +0.0093 [+0.0016, +0.0174] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | +0.0312 [0.0092, 0.0535] | yes |
| would-be A class2 >= -0.01 | +0.0045 | yes |
| class 1 (refs >= 1) >= -0.01 | -0.0066 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top500_poolstruct@top500 0.5831, combined3_regroup_top300@top300 0.54; difference +0.0431 [+0.0204, +0.0675].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0000 [-0.0037, +0.0036] | +0.0031 [-0.0012, +0.0076] | +0.0062 [+0.0005, +0.0123] | +0.0093 [+0.0016, +0.0174] |
| resampled | -0.0000 [-0.0037, +0.0036] | +0.0043 [+0.0002, +0.0089] | +0.0086 [+0.0030, +0.0149] | +0.0129 [+0.0054, +0.0216] |
| mean of kept and resampled | -0.0000 [-0.0037, +0.0036] | +0.0037 [-0.0004, +0.0081] | +0.0074 [+0.0017, +0.0135] | +0.0111 [+0.0037, +0.0192] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | +0.0074 [0.0017, 0.0135] (mean of kept and resampled) | yes |
| would-be A class2 >= -0.03 | +0.0045 | yes |
| class 1 (refs >= 1) >= -0.03 | -0.0066 | yes |

First rule (for the record): met. Adopted under the amended rule: **yes**.

