# Paired readings, no rule applied (rankers/scope.py compare)

Code 37e06ef; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/ranker-b75/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair combined3_regroup_top300_b75 300:b75 combined3_regroup_top300 300 --pair combined3_top300_b75 300:b75 combined3_top300 300 --pair combined3_regroup_top300_b75 300:b75 combined3 100 --oof combined3_regroup_top300_b75=build/rankers/b75/oof_combined3_regroup_top300_b75.parquet --oof combined3_regroup_top300=build/rankers/scope/oof_combined3_regroup_top300.parquet --oof combined3_top300_b75=build/rankers/b75/oof_combined3_top300_b75.parquet --oof combined3_top300=build/rankers/scope/oof_combined3_top300.parquet --no-rule --name compare_b75_vs_s1 --out-dir results/rankers/b75`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_b75@top300:b75 - combined3_regroup_top300@top300 | +0.0006 [-0.0080, +0.0098] | -0.0158 [-0.0295, -0.0037] | -0.0101 [-0.0300, +0.0097] | +0.0396 [+0.0154, +0.0624] | +0.0474 [+0.0246, +0.0704] | -0.0043 [-0.0087, -0.0001] | +0.0000 [-0.0048, +0.0049] | +0.0044 [-0.0017, +0.0105] | +0.0087 [+0.0009, +0.0170] |
| combined3_top300_b75@top300:b75 - combined3_top300@top300 | +0.0002 [-0.0104, +0.0098] | +0.0050 [-0.0062, +0.0174] | -0.0114 [-0.0305, +0.0089] | -0.0018 [-0.0216, +0.0166] | -0.0094 [-0.0306, +0.0114] | +0.0015 [-0.0025, +0.0055] | +0.0009 [-0.0035, +0.0051] | +0.0003 [-0.0053, +0.0058] | -0.0002 [-0.0075, +0.0067] |
| combined3_regroup_top300_b75@top300:b75 - combined3@top100 | -0.0059 [-0.0179, +0.0066] | -0.0314 [-0.0491, -0.0129] | -0.0461 [-0.0773, -0.0166] | +0.2419 [+0.2005, +0.2827] | +0.2630 [+0.2230, +0.3037] | -0.0099 [-0.0164, -0.0039] | +0.0153 [+0.0078, +0.0224] | +0.0406 [+0.0303, +0.0505] | +0.0658 [+0.0521, +0.0791] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_b75@top300:b75 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_b75 `predict/rerank_model_combined3_regroup_top300_b75.json` (md5 `28c2ccfd460495c403504b4f15ae9ab8`, TOP 300, tables tagged b75); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 -0.0029 [-0.0077, +0.0023], class1 +0.0006 [-0.0074, +0.0090], class2 -0.0076 [-0.0188, +0.0049].

Tier 2 out of fold, regrouped lists (n = 682): class2 +0.0042 [-0.0054, +0.0140].

**combined3_regroup_top300_b75@top300:b75 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_b75@top300:b75 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9201 [0.8997, 0.9383] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8215 [0.7848, 0.8532] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7691 [0.7204, 0.8131] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.6163 [0.5631, 0.6636] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_b75@top300:b75 - combined3_regroup_top300@top300 | +0.0006 [-0.0080, +0.0098] | -0.0158 [-0.0295, -0.0037] | -0.0101 [-0.0300, +0.0097] | +0.0396 [+0.0154, +0.0624] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_b75@top300:b75 - combined3_regroup_top300@top300 | 0.0178 (485) | 0.0258 (379) | 0.0397 (230) | 0.0470 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_b75@top300:b75 - combined3_regroup_top300@top300 | -0.0043 [-0.0087, -0.0001] | -0.0003 [-0.0053, +0.0047] | +0.0036 [-0.0027, +0.0097] | +0.0076 [-0.0007, +0.0161] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_b75@top300:b75 0.5874, combined3_regroup_top300@top300 0.54; difference +0.0474 [+0.0246, +0.0704].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0043 [-0.0087, -0.0001] | -0.0003 [-0.0053, +0.0047] | +0.0036 [-0.0027, +0.0097] | +0.0076 [-0.0007, +0.0161] |
| resampled | -0.0043 [-0.0087, -0.0001] | +0.0004 [-0.0044, +0.0052] | +0.0052 [-0.0008, +0.0117] | +0.0099 [+0.0023, +0.0186] |
| mean of kept and resampled | -0.0043 [-0.0087, -0.0001] | +0.0000 [-0.0048, +0.0049] | +0.0044 [-0.0017, +0.0105] | +0.0087 [+0.0009, +0.0170] |

## combined3_top300_b75@top300:b75 - combined3_top300@top300

Models: combined3_top300_b75 `predict/rerank_model_combined3_top300_b75.json` (md5 `691b1057a24286b64a1fdcff6e1862e1`, TOP 300, tables tagged b75); combined3_top300 `predict/rerank_model_combined3_top300.json` (md5 `09c7d377b69544a14eba3141f6619c09`, TOP 300).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 -0.0022 [-0.0073, +0.0028], class1 -0.0027 [-0.0110, +0.0054], class2 -0.0043 [-0.0156, +0.0072].

Tier 2 out of fold, regrouped lists (n = 682): class2 +0.0062 [-0.0019, +0.0147].

**combined3_top300_b75@top300:b75 - combined3_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_top300_b75@top300:b75 | combined3_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9218 [0.9002, 0.9399] | 0.9216 [0.8987, 0.9409] |
| class2, would-be A | 379 | 0.8547 [0.8215, 0.8827] | 0.8496 [0.8183, 0.8788] |
| class2, would-be B | 230 | 0.8070 [0.7600, 0.8490] | 0.8184 [0.7719, 0.8565] |
| class2, regrouped would-be B | 220 | 0.4332 [0.3830, 0.4826] | 0.4349 [0.3866, 0.4872] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_top300_b75@top300:b75 - combined3_top300@top300 | +0.0002 [-0.0104, +0.0098] | +0.0050 [-0.0062, +0.0174] | -0.0114 [-0.0305, +0.0089] | -0.0018 [-0.0216, +0.0166] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_top300_b75@top300:b75 - combined3_top300@top300 | 0.0202 (485) | 0.0236 (379) | 0.0394 (230) | 0.0382 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_top300_b75@top300:b75 - combined3_top300@top300 | +0.0015 [-0.0025, +0.0055] | +0.0013 [-0.0032, +0.0054] | +0.0011 [-0.0046, +0.0065] | +0.0009 [-0.0066, +0.0080] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_top300_b75@top300:b75 0.3923, combined3_top300@top300 0.4017; difference -0.0094 [-0.0306, +0.0114].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0015 [-0.0025, +0.0055] | +0.0013 [-0.0032, +0.0054] | +0.0011 [-0.0046, +0.0065] | +0.0009 [-0.0066, +0.0080] |
| resampled | +0.0015 [-0.0025, +0.0055] | +0.0005 [-0.0041, +0.0048] | -0.0004 [-0.0065, +0.0052] | -0.0014 [-0.0092, +0.0061] |
| mean of kept and resampled | +0.0015 [-0.0025, +0.0055] | +0.0009 [-0.0035, +0.0051] | +0.0003 [-0.0053, +0.0058] | -0.0002 [-0.0075, +0.0067] |

## combined3_regroup_top300_b75@top300:b75 - combined3@top100

Models: combined3_regroup_top300_b75 `predict/rerank_model_combined3_regroup_top300_b75.json` (md5 `28c2ccfd460495c403504b4f15ae9ab8`, TOP 300, tables tagged b75); combined3 `predict/rerank_model_combined3.json` (md5 `e45974868973e3ae93b25f059b24fdd4`, TOP 100).

**combined3_regroup_top300_b75@top300:b75 - combined3@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_b75@top300:b75 | combined3@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9201 [0.8997, 0.9383] | 0.9260 [0.9046, 0.9433] |
| class2, would-be A | 379 | 0.8215 [0.7848, 0.8532] | 0.8529 [0.8185, 0.8811] |
| class2, would-be B | 230 | 0.7691 [0.7204, 0.8131] | 0.8152 [0.7675, 0.8529] |
| class2, regrouped would-be B | 220 | 0.6163 [0.5631, 0.6636] | 0.3744 [0.3254, 0.4262] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_b75@top300:b75 - combined3@top100 | -0.0059 [-0.0179, +0.0066] | -0.0314 [-0.0491, -0.0129] | -0.0461 [-0.0773, -0.0166] | +0.2419 [+0.2005, +0.2827] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_b75@top300:b75 - combined3@top100 | 0.0245 (485) | 0.0362 (379) | 0.0607 (230) | 0.0822 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_b75@top300:b75 - combined3@top100 | -0.0099 [-0.0164, -0.0039] | +0.0143 [+0.0064, +0.0216] | +0.0385 [+0.0277, +0.0490] | +0.0627 [+0.0483, +0.0768] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_b75@top300:b75 0.5874, combined3@top100 0.3244; difference +0.2630 [+0.2230, +0.3037].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0099 [-0.0164, -0.0039] | +0.0143 [+0.0064, +0.0216] | +0.0385 [+0.0277, +0.0490] | +0.0627 [+0.0483, +0.0768] |
| resampled | -0.0099 [-0.0164, -0.0039] | +0.0164 [+0.0088, +0.0234] | +0.0427 [+0.0324, +0.0525] | +0.0690 [+0.0549, +0.0825] |
| mean of kept and resampled | -0.0099 [-0.0164, -0.0039] | +0.0153 [+0.0078, +0.0224] | +0.0406 [+0.0303, +0.0505] | +0.0658 [+0.0521, +0.0791] |

