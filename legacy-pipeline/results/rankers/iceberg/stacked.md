# ICEBERG's stacked test against S1 (rankers/iceberg/stacked.py)

Code eca14ff-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/iceberg/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/iceberg/stacked.py --pair combined3_regroup_top300_iceberg combined3_regroup_top300 --rule --name stacked`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_iceberg@top300 - combined3_regroup_top300@top300 | -0.0048 [-0.0112, +0.0025] | -0.0151 [-0.0280, -0.0023] | -0.0118 [-0.0296, +0.0041] | +0.0147 [-0.0089, +0.0406] | +0.0276 [+0.0065, +0.0513] | -0.0052 [-0.0092, -0.0012] | -0.0030 [-0.0078, +0.0015] | -0.0009 [-0.0072, +0.0052] | +0.0012 [-0.0068, +0.0091] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_iceberg@top300 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_iceberg `predict/rerank_model_combined3_regroup_top300_iceberg.json` (md5 `54c6838a4b0deb3c0c646e48dead88cb`, TOP 300); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

**combined3_regroup_top300_iceberg@top300 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_iceberg@top300 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9147 [0.8924, 0.9334] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8221 [0.7855, 0.8541] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7674 [0.7199, 0.8143] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.5914 [0.5356, 0.6417] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_iceberg@top300 - combined3_regroup_top300@top300 | -0.0048 [-0.0112, +0.0025] | -0.0151 [-0.0280, -0.0023] | -0.0118 [-0.0296, +0.0041] | +0.0147 [-0.0089, +0.0406] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_iceberg@top300 - combined3_regroup_top300@top300 | 0.0137 (485) | 0.0257 (379) | 0.0337 (230) | 0.0495 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_iceberg@top300 - combined3_regroup_top300@top300 | -0.0052 [-0.0092, -0.0012] | -0.0037 [-0.0086, +0.0010] | -0.0022 [-0.0085, +0.0042] | -0.0007 [-0.0088, +0.0073] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_iceberg@top300 0.5676, combined3_regroup_top300@top300 0.54; difference +0.0276 [+0.0065, +0.0513].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0052 [-0.0092, -0.0012] | -0.0037 [-0.0086, +0.0010] | -0.0022 [-0.0085, +0.0042] | -0.0007 [-0.0088, +0.0073] |
| resampled | -0.0052 [-0.0092, -0.0012] | -0.0024 [-0.0071, +0.0022] | +0.0004 [-0.0059, +0.0065] | +0.0031 [-0.0049, +0.0110] |
| mean of kept and resampled | -0.0052 [-0.0092, -0.0012] | -0.0030 [-0.0078, +0.0015] | -0.0009 [-0.0072, +0.0052] | +0.0012 [-0.0068, +0.0091] |

## Rule 3 (results/rankers/iceberg/README.md), on the first pair

| condition | value | holds |
|---|---|---|
| board at p2B 0.2 > 0 with its interval above 0 | -0.0009 [-0.0072, +0.0052] | no |
| would-be A class 2 >= -0.03 | -0.0151 | yes |
| class 1 (refs >= 1) >= -0.03 | -0.0048 | yes |

**Adopted: no.**

