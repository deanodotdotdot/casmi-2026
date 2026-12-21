# Paired readings, no rule applied (rankers/scope.py compare)

Code 385dc89; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/frag3/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair combined3_regroup_top300_frag3r 300 combined3_regroup_top300 300 --pair combined3_regroup_top300_frag3a 300 combined3_regroup_top300 300 --pair combined3_regroup_top300_t6_i2 300 combined3_regroup_top300 300 --no-rule --name compare_s1_i2 --out-dir results/rankers/frag3`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_frag3r@top300 - combined3_regroup_top300@top300 | +0.0001 [-0.0056, +0.0062] | -0.0051 [-0.0137, +0.0032] | +0.0063 [-0.0074, +0.0198] | -0.0013 [-0.0165, +0.0134] | -0.0069 [-0.0235, +0.0107] | -0.0014 [-0.0042, +0.0012] | -0.0018 [-0.0049, +0.0012] | -0.0022 [-0.0061, +0.0016] | -0.0026 [-0.0078, +0.0022] |
| combined3_regroup_top300_frag3a@top300 - combined3_regroup_top300@top300 | -0.0086 [-0.0158, -0.0014] | -0.0185 [-0.0337, -0.0052] | -0.0062 [-0.0208, +0.0074] | +0.0023 [-0.0166, +0.0241] | +0.0255 [+0.0066, +0.0473] | -0.0068 [-0.0113, -0.0024] | -0.0054 [-0.0104, -0.0005] | -0.0040 [-0.0101, +0.0017] | -0.0026 [-0.0102, +0.0047] |
| combined3_regroup_top300_t6_i2@top300 - combined3_regroup_top300@top300 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_frag3r@top300 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_frag3r `predict/rerank_model_combined3_regroup_top300_frag3r.json` (md5 `1795fb38b19bd2430ab866357e0f8ee0`, TOP 300); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

**combined3_regroup_top300_frag3r@top300 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_frag3r@top300 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9196 [0.8980, 0.9380] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8322 [0.7987, 0.8624] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7855 [0.7371, 0.8284] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.5754 [0.5221, 0.6256] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_frag3r@top300 - combined3_regroup_top300@top300 | +0.0001 [-0.0056, +0.0062] | -0.0051 [-0.0137, +0.0032] | +0.0063 [-0.0074, +0.0198] | -0.0013 [-0.0165, +0.0134] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_frag3r@top300 - combined3_regroup_top300@top300 | 0.0118 (485) | 0.0169 (379) | 0.0272 (230) | 0.0299 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_frag3r@top300 - combined3_regroup_top300@top300 | -0.0014 [-0.0042, +0.0012] | -0.0015 [-0.0049, +0.0017] | -0.0016 [-0.0061, +0.0026] | -0.0018 [-0.0074, +0.0036] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_frag3r@top300 0.5332, combined3_regroup_top300@top300 0.54; difference -0.0069 [-0.0235, +0.0107].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0014 [-0.0042, +0.0012] | -0.0015 [-0.0049, +0.0017] | -0.0016 [-0.0061, +0.0026] | -0.0018 [-0.0074, +0.0036] |
| resampled | -0.0014 [-0.0042, +0.0012] | -0.0021 [-0.0052, +0.0010] | -0.0028 [-0.0072, +0.0015] | -0.0034 [-0.0094, +0.0021] |
| mean of kept and resampled | -0.0014 [-0.0042, +0.0012] | -0.0018 [-0.0049, +0.0012] | -0.0022 [-0.0061, +0.0016] | -0.0026 [-0.0078, +0.0022] |

## combined3_regroup_top300_frag3a@top300 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_frag3a `predict/rerank_model_combined3_regroup_top300_frag3a.json` (md5 `d4b17ba798b74e48806aae67f6da75b0`, TOP 300); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

**combined3_regroup_top300_frag3a@top300 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_frag3a@top300 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9109 [0.8891, 0.9306] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8188 [0.7821, 0.8505] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7730 [0.7257, 0.8180] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.5790 [0.5257, 0.6327] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_frag3a@top300 - combined3_regroup_top300@top300 | -0.0086 [-0.0158, -0.0014] | -0.0185 [-0.0337, -0.0052] | -0.0062 [-0.0208, +0.0074] | +0.0023 [-0.0166, +0.0241] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_frag3a@top300 - combined3_regroup_top300@top300 | 0.0144 (485) | 0.0285 (379) | 0.0282 (230) | 0.0407 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_frag3a@top300 - combined3_regroup_top300@top300 | -0.0068 [-0.0113, -0.0024] | -0.0066 [-0.0117, -0.0015] | -0.0064 [-0.0123, -0.0004] | -0.0061 [-0.0139, +0.0014] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_frag3a@top300 0.5655, combined3_regroup_top300@top300 0.54; difference +0.0255 [+0.0066, +0.0473].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0068 [-0.0113, -0.0024] | -0.0066 [-0.0117, -0.0015] | -0.0064 [-0.0123, -0.0004] | -0.0061 [-0.0139, +0.0014] |
| resampled | -0.0068 [-0.0113, -0.0024] | -0.0043 [-0.0092, +0.0007] | -0.0017 [-0.0081, +0.0044] | +0.0009 [-0.0073, +0.0089] |
| mean of kept and resampled | -0.0068 [-0.0113, -0.0024] | -0.0054 [-0.0104, -0.0005] | -0.0040 [-0.0101, +0.0017] | -0.0026 [-0.0102, +0.0047] |

## combined3_regroup_top300_t6_i2@top300 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_t6_i2 `predict/rerank_model_combined3_regroup_top300_t6_i2.json` (md5 `e89dcbcbc296eb53c8ab15e3039d5762`, TOP 300); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

**combined3_regroup_top300_t6_i2@top300 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_t6_i2@top300 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9195 [0.8976, 0.9387] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8373 [0.8039, 0.8674] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7792 [0.7299, 0.8225] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.5767 [0.5240, 0.6259] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_t6_i2@top300 - combined3_regroup_top300@top300 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_t6_i2@top300 - combined3_regroup_top300@top300 | 0.0000 (485) | 0.0000 (379) | 0.0000 (230) | 0.0000 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_t6_i2@top300 - combined3_regroup_top300@top300 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_t6_i2@top300 0.54, combined3_regroup_top300@top300 0.54; difference +0.0000 [+0.0000, +0.0000].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| resampled | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| mean of kept and resampled | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

